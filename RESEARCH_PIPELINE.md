# Qwen-Image-2.1-Turbo on 4 GB VRAM (RTX 3050 `sm_86`) — Research Pipeline

## Hardware Envelope (`sqex`)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop (`SM 8.6`, 3,790 MiB usable VRAM, 95 W TGP)
- **PCIe:** Gen4 x8 — **13.25 GB/s** measured pinned H2D
- **NVMe:** Micron 2400 PCIe Gen4 — **4.29 GB/s** measured cold `O_DIRECT` into 4K-aligned pinned RAM (0 OS page cache)
- **CPU / RAM:** AMD Ryzen 7 6800HS (16T), 14 GiB RAM (~5.8 GiB available), 284 GB NVMe free
- **Measured Real-Weight Performance (`1024 × 1024`, 0 MiB Swap):**
  - **ConvRot-256 + TN INT8 Linear (`M=4096, K=4096, N=12288`):** **11.59 ms** (`35.6` eff. TOPS, **2.28× BF16**, CosSim `0.999927`)
  - **Real 32L DiT 8-Step `1024²` Denoise (NVMe `O_DIRECT` + Prefix KV Cache):** **31.97 s total** (`4.07 s` prefill, `3.99 s/step` KV-cached), **1,827 MiB peak VRAM**, **2,386 MiB RSS**, **0.0 MiB swap**
  - **Real `AutoencoderKLQwenImage21` Tiled `1024²` RGBA VAE Decode:** **4.05 s**, **1,278 MiB peak VRAM**

## Step-by-Step Pipeline

### Phase 0 — Hardware Roofline & Stream Overlap [DONE]
- Measured pinned PCIe H2D bandwidth, `sm_86` FP16/BF16/INT8 GEMM throughput, SDPA latency, and 2-slot async overlap.
- Artifacts: `benchmarks/bench_roofline.py`, `benchmarks/bench_kernels.py`, `benchmarks/bench_tn_async.py`.

### Phase 1 — Model Anatomy & Storage/RAM Staging [ALMOST DONE — TEXT ENCODER DOWNLOADING]
- [x] Inspected `abenzerps/Qwen-Image-2.1-Turbo-Quantized` & `Qwen/Qwen-Image-2.1-Turbo` exact anatomy (`docs/PHASE1_ANATOMY.md`).
- [x] Benchmarked NVMe `O_DIRECT` → 4-slot pinned RAM → 2-slot VRAM 3-tier pipeline (`benchmarks/bench_nvme_staging.py`).
- [x] Pulled DiT `int8_convrot` (6.8 GiB), VAE `bf16` (645 MiB), and all base configs/tokenizer; packed DiT into 4K-aligned NVMe arena (`models/arena_dit/`, 1.66 s full 32L stream).
- [/] Pulling `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (9.35 GB) in background job.

### Phase 2 — Fixed Reference & Baseline Suite [READY TO RUN ONCE TE DOWNLOAD FINISHES]
- [x] Locked 10-prompt evaluation suite (`eval/prompts.json`): dense typography, faces/hands, fine textures, spatial layout, RGBA transparency.
- [ ] Run `src/generate.py --prompts-file eval/prompts.json` to capture all 10 reference PNGs and full end-to-end metrics (`outputs/baseline_int8_convrot/metrics.json`).

### Phase 3 — Custom CUDA / Triton Low-VRAM Engine [DONE — READY FOR END-TO-END RUN]
- [x] **3A. Static-Arena Async Streamer (`src/arena_streamer.py`):** 4K-aligned offline block packer + 3-tier NVMe `O_DIRECT` → 4-slot pinned host ring → 2-slot VRAM ring streamer.
- [x] **3B. Native `sm_86` INT8 ConvRot Linear Kernel (`src/convrot_int8.py`):** Tensor-Core `H_16 ⊗ H_16` Regular Hadamard-256 + dynamic per-row INT8 quant + TN `_int_mm` + fused BF16 dequant epilogue (shared quant across Q/K/V and Gate/Proj).
- [x] **3C. Fused DiT Ops & Single-Stream DiT Engine (`src/fused_ops.py`, `src/dit_engine.py`):** Triton-fused AdaLN-Zero / tanh-residual / SwiGLU + 3D RoPE + QK-Norm + block-causal FlashAttention-2 with Prefix KV Cache reuse + 8-step FlowMatch Euler sampler. Verified on real 32L weights (`31.97 s` 8-step `1024²`, `1,827 MiB` VRAM, `0` swap).
- [x] **3D. Tiled RGBA VAE & Streaming Text Encoder (`src/vae_decoder.py`, `src/text_encoder.py`, `src/generate.py`):** Verified real `1024²` RGBA tiled VAE decode (`4.05 s`, `1,278 MiB` VRAM); built streaming 36L `Qwen3-VL-8B` INT8 ConvRot encoder with ConvRot-256 un-rotated `embed_tokens` lookup, pre-norm layer-35 extraction, and persistent disk prompt cache.

### Phase 4 — Algorithmic Acceleration & Pareto Frontier [NEXT]
- Sweep: **8-step Turbo** vs **6-step / 4-step** × **feature caching (TeaCache/TaylorSeer)** × **resolution (`512²` draft → `1024²`)**.
- Evaluate every operating point on `eval/prompts.json`: speed, 20-run stability soak test, LPIPS/SSIM/PSNR/DINOv2/CLIP/OCR vs 8-step reference.
