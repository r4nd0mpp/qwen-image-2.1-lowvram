# Phase 1 — Model Anatomy & NVMe-to-VRAM Staging Analysis

## 1. Exact Model Anatomy (`abenzerps/Qwen-Image-2.1-Turbo-Quantized` & `Qwen/Qwen-Image-2.1-Turbo`)

### 1.1 DiT Backbone (`qwen-image-2.1-turbo-int8_convrot.safetensors`, 7.257 GB)
- **Architecture:** `QwenImage21Transformer2DModel` — 32-layer Single-Stream DiT (7.12B params)
  - `hidden_size = 4096`, `num_attention_heads = 32`, `attention_head_dim = 128`, `mlp_ratio = 3` (`12288`)
  - `in_channels = 64`, `out_channels = 64`, `patch_size = 1`, `axes_dims_rope = [16, 56, 56]`
  - `causal_condition = true`: block-causal attention (text tokens causal, image tokens bidirectional) enabling **prefix KV cache reuse** across denoising steps 1..7.
  - **Turbo Schedule:** 8 steps, `CFG = 1.0`, `sample_sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]`.
- **Tensor Breakdown (745 tensors total):**
  - **32 Transformer Blocks (`transformer_blocks.0..31`)** — **208.17 MiB/block** (6.66 GiB total), 23 tensors/block:
    - Attention Q/K/V/Out: `4 × [4096, 4096]` `I8` (16.00 MiB each) + `F32 [4096, 1]` `weight_scale` + `U8 [72]` `comfy_quant`
    - QK-Norm: `norm_q.weight`, `norm_k.weight` `BF16 [128]`
    - SwiGLU MLP: `gate_layer [12288, 4096]`, `proj [12288, 4096]`, `out [4096, 12288]` `I8` (48.00 MiB each) + `F32 [N, 1]` `weight_scale` + `U8 [72]` `comfy_quant`
  - **9 Resident Non-Block Tensors (259.01 MiB total, all `BF16`):**
    - `img_in.weight [4096, 64]` (0.50 MiB), `proj_out.weight [64, 4096]` (0.50 MiB)
    - `modulation.1.weight [16384, 4096]` (128.00 MiB) — shared AdaLN modulation
    - `norm_out.linear.weight [4096, 4096]` (32.00 MiB)
    - `time_text_embed.timestep_embedder.linear_1 [4096, 256]` (2.00 MiB), `linear_2 [4096, 4096]` (32.00 MiB)
    - `txt_in.in_layer [4096, 4096]` (32.00 MiB), `txt_in.out_layer [4096, 4096]` (32.00 MiB), `txt_in.text_norm [4096]` (0.01 MiB)

### 1.2 `INT8 ConvRot` Quantization Schema (`int8_tensorwise`)
- **Marker (`comfy_quant` UTF-8 JSON):** `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`
- **Storage layout:** Weights are stored row-major `[N, K]` in `int8` — `.t()` is directly column-major `[K, N]` for native `sm_86` TN `torch._int_mm` (46.5 TOPS, 3× FP16).
- **Exact ConvRot math:** Offline weights were rotated along `in_features` in groups of 256 by the symmetric orthogonal **Regular Hadamard** matrix $H_{256} = \frac{1}{16} H_4^{\otimes 4}$, where:
  $$H_4 = \begin{bmatrix} 1 & 1 & 1 & -1 \\ 1 & 1 & -1 & 1 \\ 1 & -1 & 1 & 1 \\ -1 & 1 & 1 & 1 \end{bmatrix}$$
- **Runtime W8A8 forward pass:**
  1. Rotate activations $X \in \mathbb{R}^{M \times K}$ along $K$ in groups of 256: $\tilde{X} = X H_{256}$ (fused in Triton).
  2. Dynamic per-row symmetric INT8 quantization: $s_x[m] = \max_k |\tilde{X}[m, k]| / 127$, $X_{q} = \text{round}(\tilde{X} / s_x).\text{clamp}(-127, 127)$.
  3. TN INT8 Tensor Core GEMM: $C_{\text{int32}} = \text{torch.\_int\_mm}(X_q, W_q^T)$.
  4. Epilogue dequantization: $Y = (C_{\text{int32}}.\text{float}() \cdot s_x \cdot s_w^T).\text{to}(\text{bf16})$.

### 1.3 VAE & Text Encoder
- **VAE (`vae/qwen_image_2.1_vae_bf16.safetensors`):** 0.675 GB, 238 `BF16` tensors, 64-channel RGBA autoencoder with 16× spatial compression (`1024² → 64×64 = 4096` latent tokens). Fits completely in VRAM after DiT offload.
- **Text Encoder (`text_encoders/qwen3vl_8b_int8_convrot.safetensors`):** 9.351 GB, 1,258 tensors in the exact same `int8_tensorwise` + `convrot` (groupsize 256) format. Can be streamed once per prompt (~2.2 s NVMe read time) or swapped with a 4-bit `Qwen3-VL-8B` variant; embeddings cached for repeated seeds.

---

## 2. NVMe → Pinned RAM → VRAM 3-Tier Staging Benchmark (`benchmarks/bench_nvme_staging.py`)

Measured on `sqex` (RTX 3050 4 GB `sm_86`, 14 GiB RAM / 5.8 GiB available, Micron 2400 PCIe Gen4 NVMe) with **exact `D=4096, MLP=12288` 208 MiB/block shapes** (`M=4096`, `S=4352`, 32 layers, GEMM + SDPA):

| Path | Metric | Result | Notes |
| --- | --- | --- | --- |
| Cold NVMe buffered `pread` → pinned RAM | Bandwidth | **2.17 GB/s** (`100.7 ms/blk`) | Too slow to hide behind 58.1 ms compute |
| Cold NVMe `O_DIRECT` → 4K-aligned pinned RAM | Bandwidth | **4.29 GB/s** (`50.8 ms/blk`) | **2.0× faster, 0 OS page cache** |
| Resident Compute (32L, true `D=4096`) | Latency | **1.859 s/step** (`58.1 ms/L`) | GEMM + SDPA roofline |
| 2-Tier Pinned RAM → 2-slot VRAM async | Latency | **1.822 s/step** (`-2.0%`) | 0% PCIe overhead |
| **3-Tier NVMe `O_DIRECT` → 4-slot RAM → 2-slot VRAM** | **Latency** | **1.979 s/step (+6.5%)** | **15.8 s for 8-step 1024² denoise** |
| **3-Tier Memory Footprint** | **VRAM / RSS / Swap** | **982.2 MiB / 1,800.8 MiB / 0.0 MiB** | Well within `< 2.0 GiB` VRAM & `< 2.5 GiB` RAM |

### Architectural Implication
Packing the 32 DiT blocks into a single 4K-aligned contiguous arena file (`32 × 208.19 MiB`) allows a single `O_DIRECT` `pread` per block into a 4-slot pinned host ring buffer (832 MiB) feeding a 2-slot VRAM ring buffer (416 MiB) plus 259 MiB resident non-block weights — achieving **93.9% of resident GPU roofline** straight from NVMe with **zero swap**.
