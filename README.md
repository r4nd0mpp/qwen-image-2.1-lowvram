# qwen-image-2.1-lowvram

[![Release](https://img.shields.io/github/v/release/r4nd0mpp/qwen-image-2.1-lowvram)](https://github.com/r4nd0mpp/qwen-image-2.1-lowvram/releases)
[![CUDA 13.4](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch 2.15+](https://img.shields.io/badge/PyTorch-2.15%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Run the full **16.22B Qwen-Image-2.1** stack (`7.12B` DiT + `8.77B` Qwen3-VL text encoder + `0.34B` RGBA VAE, ~32.4 GiB BF16) inside **~1.1–1.2 GiB peak DiT VRAM** (down to **962 MiB** in full W4A4 mode) with **0.0 MiB swap** on a 4 GB NVIDIA RTX 3050 Laptop (`sm_86`, CUDA 13.4, PyTorch 2.15+, Triton 3.9+). Ships with the `qwen21` CLI and a FastAPI Web Studio.

| Dense Typography (1024×1024) | Native 4-Ch RGBA Sticker (1024×1024) | Photorealistic 35mm (1024×1024) |
| :---: | :---: | :---: |
| ![Dense Typography](docs/assets/sample_typography.jpg) | ![Native 4-Ch RGBA Sticker](docs/assets/sample_rgba_sticker.png) | ![Photorealistic 35mm](docs/assets/sample_photoreal.jpg) |

## Architecture

- **Native `sm_86` W4A4 INT4 Tensor Cores**: NVRTC `mma.sync.m16n8k64.s4` (81.8 TOPS, zero `nvcc`) paired with Rank-32 SVDQuant.
- **SageAttention INT8-QK FlashAttention**: 1.52× attention speedup with 0.9885 SSIM fidelity.
- **Fused Triton 3.9 Kernels**: Fused QK-Norm+3D RoPE, SwiGLU+ConvRot-256, and Hybrid INT8 GEMM+BF16 epilogue.
- **Dynamic TeaCache & Fast Preview**: Zero-block AdaLN input-delta caching with damped 1st-order Taylor velocity prediction (`10.91 s` at `1024×1024`, `7.34 s` at `768×768`).
- **3-Tier NVMe `O_DIRECT` Streamer**: Block-wise streaming with 0.0 MiB swap, per-request unload, and `malloc_trim(0)`.
- **Complete Inference Stack**: T2I, True Qwen3-VL Vision TI2I (`model.visual.*` + 3D M-RoPE + DeepStack, `1.14 GiB` VRAM), configurable `20–50` step shifted Base schedule + CFG rescale, Native 4-Ch RGBA, LoRA, `qwen21` CLI, and FastAPI Web Studio.

## Benchmarks

Measured on a **4 GB NVIDIA RTX 3050 Laptop** (`sm_86`, CUDA 13.4, **0.0 MiB swap**).

| Version | Milestone | Per-Step (NVMe / RAM) | Peak DiT VRAM | Total Denoise |
| :--- | :--- | :--- | :--- | :--- |
| `v0.2.0` | Baseline (CUDA 13.4 + NF4 ConvRot-256) | 2.913 s / 2.803 s | 1,495 MiB | 18.42 s (6-pass) |
| `v0.2.1` | + Fused QK-Norm+RoPE+BHSD (7.94×) | 2.592 s / 2.478 s | 1,498 MiB | 16.48 s |
| `v0.2.2` | + Fused SwiGLU+ConvRot-256 (1.51×) | 2.559 s / 2.453 s | 1,302 MiB | 16.59 s |
| `v0.3.0` | + Hybrid Fused INT8 GEMM+BF16 Epilogue | 2.498 s / 2.391 s | 1,106 MiB | 15.07–15.99 s |
| `v0.4.0` | + SageAttention INT8-QK FlashAttention (1.52×, SSIM 0.9885) | 2.338 s / 2.232 s | 1,151 MiB | 14.47 s |
| `v0.5.0` | + Native `sm_86` W4A4 INT4 + SVDQuant — Hybrid (`--precision w4a4`, SSIM 0.9675) | 2.116 s / 1.974 s | 1,179 MiB | 13.69 s (6-pass) |
| `v0.5.0` | + Native `sm_86` W4A4 INT4 + SVDQuant — Full (`--precision w4a4_full`, SSIM 0.9273) | 2.084 s / 1.796 s | 962 MiB (0.94 GiB) | 12.51 s (6-pass) |
| `v0.6.0` | + Dynamic TeaCache (`--preset teacache`, 1024×1024, SSIM 0.9414, crisp OCR) | — | 1,235 MiB | **10.91 s** (5/8 passes) |
| `v0.6.0` | + 768×768 Fast Preview (`--preset preview`, crisp OCR) | — | **1,009 MiB** (0.99 GiB) | **7.34 s** (4/5 passes) |

## Quickstart

```bash
# 1. Install dependencies (CUDA 13.4 / cu134)
./install.sh

# 2. Verify environment and download model weights
qwen21 doctor
qwen21 setup

# 3. Build the W4A4 hybrid SVDQuant arena (~24 s)
python -m src.svdquant_arena

# 4. Generate images via CLI
qwen21 generate "A crisp editorial poster with dense typography" --preset teacache --precision w4a4
qwen21 generate "A sunlit 35mm street portrait in Tokyo" --preset preview --precision w4a4

# 5. Launch the FastAPI Web Studio
qwen21 serve --host 0.0.0.0 --port 7860
```

## Presets

| Preset | Resolution | Passes / Mode | Use Case |
| :--- | :--- | :--- | :--- |
| `preview` | 768×768 | 4/5 TeaCache | Rapid draft iteration (`~7.3 s`, `~1.0 GiB` VRAM) |
| `teacache` | 1024×1024 | 5/8 TeaCache | Fastest full-res generation (`~10.9 s`, 0.9414 SSIM, crisp OCR) |
| `fast` | 1024×1024 | 6/8 TaylorSeer | Static Pareto-optimal 1024×1024 |
| `turbo` | 1024×1024 | 5/8 TaylorSeer | Static 5-pass 1024×1024 |
| `quality` | 1024×1024 | 8/8 full Turbo | Maximum adherence and dense typography |
| `hd` | 1280×1280 | 8/8 full Turbo | High-resolution square output |
| `wide` | 1536×1024 | 8/8 full Turbo | 3:2 widescreen framing |
| `uhd` | 1536×1536 | 8/8 chunked MLP | Ultra-high-definition square output |
| `4mp` | 2048×2048 | 8/8 chunked MLP | 4-megapixel output on 4 GB VRAM |
| `draft` | 512×512 | 8/8 full Turbo | Minimal-latency 512×512 test draft |

## Documentation & License

- [ROADMAP.md](ROADMAP.md) — Engineering milestones and upcoming releases
- [CHANGELOG.md](CHANGELOG.md) — Full version history through `v0.7.0`
- [docs/PHASE10_CUDA13_KERNEL_RESEARCH.md](docs/PHASE10_CUDA13_KERNEL_RESEARCH.md) — CUDA 13.4, Triton 3.9, and `sm_86` INT4 kernel research notes
- [LICENSE](LICENSE) — Apache-2.0
