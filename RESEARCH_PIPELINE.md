# Qwen-Image-2.1-Turbo on 4 GB VRAM (RTX 3050 `sm_86`) — Research Pipeline

## Hardware Envelope (`sqex`)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop (`SM 8.6`, 3,790 MiB usable VRAM, 95 W TGP)
- **PCIe:** Gen4 x8 — **13.25 GB/s** measured pinned H2D
- **NVMe:** Micron 2400 PCIe Gen4 — **4.29 GB/s** measured cold `O_DIRECT` into 4K-aligned pinned RAM (0 OS page cache)
- **CPU / RAM:** AMD Ryzen 7 6800HS (16T), 14 GiB RAM (~5.8 GiB available), 284 GB NVMe free
- **Measured Real-Weight Performance (`1024 × 1024`, 0 MiB Swap):**
  - **ConvRot-256 + TN INT8 Linear (`M=4096, K=4096, N=12288`):** **11.59 ms** (`35.6` eff. TOPS, **2.28× BF16**, CosSim `0.999927`)
  - **Real 32L DiT 8-Step `1024²` Denoise (NVMe `O_DIRECT` + Prefix KV Cache):** **31.82 – 32.15 s steady-state** (`3.98 – 4.02 s/step`), **1,878 – 1,923 MiB peak VRAM**, **2,711 – 2,716 MiB RSS**, **0.0 MiB swap**
  - **Real `AutoencoderKLQwenImage21` Tiled `1024²` RGBA VAE Decode:** **3.51 – 3.60 s**, **1,367 MiB peak VRAM**

## Step-by-Step Pipeline

### Phase 0 — Hardware Roofline & Stream Overlap [DONE]
- Measured pinned PCIe H2D bandwidth, `sm_86` FP16/BF16/INT8 GEMM throughput, SDPA latency, and 2-slot async overlap.
- Artifacts: `benchmarks/bench_roofline.py`, `benchmarks/bench_kernels.py`, `benchmarks/bench_tn_async.py`.

### Phase 1 — Model Anatomy & Storage/RAM Staging [DONE]
- [x] Inspected `abenzerps/Qwen-Image-2.1-Turbo-Quantized` & `Qwen/Qwen-Image-2.1-Turbo` exact anatomy (`docs/PHASE1_ANATOMY.md`).
- [x] Benchmarked NVMe `O_DIRECT` → 4-slot pinned RAM → 2-slot VRAM 3-tier pipeline (`benchmarks/bench_nvme_staging.py`).
- [x] Pulled DiT `int8_convrot` (6.8 GiB), VAE `bf16` (645 MiB), `Qwen3-VL-8B` `int8_convrot` (8.8 GiB), and all base configs/tokenizer; packed DiT (`models/arena_dit/`, 1.66 s stream) and Text Encoder (`models/arena_text_encoder/`) into 4K-aligned NVMe arenas.

### Phase 2 — Fixed Reference & Baseline Suite [DONE]
- [x] Locked 10-prompt evaluation suite (`eval/prompts.json`): dense typography, faces/hands, fine textures, spatial layout, RGBA transparency.
- [x] Completed full 10-prompt `1024 × 1024` baseline (`outputs/baseline_int8_convrot/metrics.json`, `405.1 s` total), verified RGBA alpha channels (`59.6%` / `67.6%` transparent) and Tesseract OCR (`100%` recall on `typo_book_cover`).

### Phase 3 — Custom CUDA / Triton Low-VRAM Engine [DONE]
- [x] **3A. Static-Arena Async Streamer (`src/arena_streamer.py`):** 4K-aligned offline block packer + 3-tier NVMe `O_DIRECT` → 4-slot pinned host ring → 2-slot VRAM ring streamer (with clean `stop_ev` teardown on consumer OOM).
- [x] **3B. Native `sm_86` INT8 ConvRot Linear Kernel (`src/convrot_int8.py`):** Tensor-Core `H_16 ⊗ H_16` Regular Hadamard-256 + dynamic per-row INT8 quant + TN `_int_mm` + fused BF16 dequant epilogue.
- [x] **3C. Fused DiT Ops & Single-Stream DiT Engine (`src/fused_ops.py`, `src/dit_engine.py`):** Triton-fused AdaLN-Zero / tanh-residual / SwiGLU + 3D RoPE + QK-Norm + block-causal FlashAttention-2 with Prefix KV Cache reuse + 8-step FlowMatch Euler sampler.
- [x] **3D. Tiled RGBA VAE & Streaming Text Encoder (`src/vae_decoder.py`, `src/text_encoder.py`, `src/generate.py`):** Verified real `1024²` RGBA tiled VAE decode and streaming 36L `Qwen3-VL-8B` INT8 ConvRot encoder with persistent disk prompt cache.

### Phase 4 — Algorithmic Acceleration, High-Parameter Stress & Pareto Frontier [DONE]
- [x] **4A. 5-Config Pareto Sweep (`src/phase4_pareto.py`):** `8step_taylorseer_skip2` won the Pareto frontier at **28.51 s** (`1.25×` speedup, **25.65 dB PSNR / 0.9294 SSIM**, `1,850 MiB` VRAM).
- [x] **4B. High-Parameter Stress (`src/phase4_high_params.py`):** Verified `1280 × 1280` (`46.3 s`, `2,427 MiB` VRAM, 100% OCR, clean RGBA) and `1536 × 1024` (`44.0 s`, `2,368 MiB` VRAM); established 4 GB VRAM ceiling at `6,400` latent tokens (`1536²` fails fast in `1.69 s` after `arena_streamer.py` deadlock fix); benchmarked 12/16-step and `CFG=2.5`.
- [x] **4C. 20-Run Stability Soak (`outputs/pareto/soak_test.json`):** 20/20 runs passed — **p50 `23.88 s`**, p95 `31.65 s`, **`1,784.2 MiB` VRAM (`+0.4 MiB` drift)**, **`0.0 MiB` swap**, `77.7 °C` max temp. Full report in `docs/PHASE4_PARETO_REPORT.md`.

### Phase 5 — Installable Auto-Config Package & Local Web Demo [DONE]
- [x] **Package & CLI (`pyproject.toml`, `src/auto_config.py`, `src/cli.py`, `README.md`):** Installable `qwen21` CLI with live hardware auto-detection, 6 Pareto-backed presets (`fast`, `turbo`, `quality`, `hd`, `wide`, `draft`), and OOM token guardrails (`tests/test_auto_config.py`).
- [x] **Minimal Web Testing UI (`src/web_demo.py`, `qwen21 serve`):** FastAPI single-GPU-locked web demo with preset selector, sample prompts, RGBA checkerboard preview, live VRAM/latency telemetry, and PNG download (`tests/test_web_demo.py`).
