# Changelog

## [0.4.0] - 2026-12-11

### Performance (Milestone 2 — SageAttention-Style INT8-QK FlashAttention)
- **INT8-QK / BF16-PV FlashAttention (`src/sage_attention.py::sage_attention_int8`):**
  - Per-token INT8 `Q` quantization + softmax-invariant channel-mean `K`-smoothing + per-64-block INT8 `K` quantization on `sm_86` INT8 Tensor Cores (`1.52×` faster attention: `634.5 ms → 417.7 ms/step`).
  - **Quality gate passed:** `cos = 0.99993` unit accuracy, **`PSNR = 29.89 dB` / `SSIM = 0.9885`** end-to-end vs. BF16 FlashAttention-2, `100%` OCR.
  - **Speed:** 32-block NF4 step dropped to **`2.338 s` NVMe (`-19.7%` vs `v0.2.0`)** / **`2.232 s` RAM (`-20.4%`)**; 6-pass `1024 × 1024` denoise dropped to **`15.33 s`** (`1,179 MiB` DiT VRAM, `0.0 MiB` swap).
  - Supports `QWEN21_ATTN_BACKEND=sage_int8|sdpa` toggle for A/B comparison.

## [0.3.0] - 2026-12-11

### Performance & Memory (Milestone 1 — Fused `sm_86` INT8 GEMM + BF16 Epilogue)
- **Hybrid Fused Triton 3.9 INT8 GEMM + BF16 Epilogue (`src/convrot_int8.py::fused_int8_gemm_bf16`):**
  - Dispatches `N >= K` projections (160/224 calls/step: `Q/K/V/Out` + `MLP gate/proj`) through a single Triton 3.9 `tl.dot(int8, int8)` + register-fused `xs * ws -> BF16` kernel, eliminating the `204 MiB` `[4160, 12288]` `INT32` accumulator buffer.
  - **Bit-exact:** `max_diff = 0.000000` vs. `torch._int_mm + _dequant_i32_epilogue_kernel` (`13/13` tests passing).
  - **Peak DiT VRAM (`1024 × 1024` NF4):** dropped to **`1,106 MiB` (`1.08 GiB`)** — `-389 MiB` lower than `v0.2.0` (`0.0 MiB` swap).
  - **32-block step speed:** **`2.498 s` NVMe** (`-14.2%`) / **`2.391 s` RAM** (`-14.7%`).

## [0.2.2] - 2026-12-11

### Performance & Memory (CUDA 13.4 / Triton 3.9 Kernel Research)
- **Fused SwiGLU + ConvRot-256 Triton Kernel (`src/convrot_int8.py::quantize_swiglu_convrot_256`):**
  - `1.51×` microbenchmark speedup (`125.4 ms` → `82.9 ms` per 32-block step, **`cos = 1.0000000`** bit-exact).
  - Eliminated the intermediate `102 MiB` `[S, 12288]` BF16 MLP activation tensor, slashing end-to-end `1024 × 1024` DiT peak VRAM by **`-196 MiB`** (`1,521 MiB` → **`1,326 MiB` / `1.29 GiB`**).
  - Reduced 32-block NVMe step time to **`2.559 s`** (`-12.2%` vs `v0.2.0`) with `other_cuda` down to `14.7 ms` (`0.6%`).
- Added unit test in `tests/test_fused_kernels.py` (`12/12` passing) and updated `docs/PHASE10_CUDA13_KERNEL_RESEARCH.md`.

## [0.2.1] - 2026-12-11

### Performance (CUDA 13.4 / Triton 3.9 Kernel Research)
- **Fused QK-Norm + 3D RoPE + BHSD Transpose Triton Kernel (`src/fused_ops.py::fused_rmsnorm_rope_bhsd`):**
  - `7.94×` microbenchmark speedup (`389.3 ms` → `49.0 ms` per 32-block step, `cos = 0.9999962`).
  - Eliminated 97.2% of `other_cuda` overhead (`526.7 ms` → `14.7 ms`) and 90.9% of non-H2D device copies.
  - Real end-to-end `1024 × 1024` NF4 speedup: **`2.913 s` → `2.592 s/step`** (`11.0%` faster), dropping 6-pass `fast` denoise from **`18.42 s` → `16.48 s`** (`0.0 MiB` swap, `1,521 MiB` DiT VRAM).
- Added CUDA 13.4 per-step profiler (`benchmarks/bench_cuda_profile_nf4.py`), roofline/before-after report (`docs/PHASE10_CUDA13_KERNEL_RESEARCH.md`), and kernel accuracy test (`tests/test_fused_kernels.py`).

## [0.2.0] - 2026-12-11

### Added
- **Group-128 NF4 ConvRot-256 engine (`src/nf4_arena.py`):** `0.584 ms` Triton NF4→INT8 unpack kernel cutting DiT arena size by 49% (`6.60 GiB` → `3.35 GiB`) and running `1024 × 1024` 6-pass generation in `~17.4–18.4 s` at `~1.5 GiB` VRAM.
- **Pure-PyTorch GGUF v3 → NF4 packer (`src/gguf_packer.py`):** Supports `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, and `F32` checkpoints via `qwen21 pack-gguf` and `--precision gguf_nf4`.
- **Tiled RGBA VAE encoder & FlowMatch Img2Img (`src/vae_encoder.py`):** Exact `42.47 dB` PSNR / `0.9939` SSIM round-trip and `--init-image` / `--strength` editing in CLI and Web Studio.
- **Generic runtime LoRA loader (`src/lora_loader.py`):** Supports `diffusers` and Kohya/ComfyUI `.safetensors` in `models/loras/` with zero arena repacking (`< 150 MiB` VRAM).
- **Token-chunked SwiGLU MLP:** Unlocks `1536 × 1536` and `2048 × 2048` on 4 GB VRAM.
- **Public installer & diagnostics:** One-command `install.sh` (**PyTorch 2.15+cu134** / CUDA 13.4 + Triton 3.9), `qwen21 doctor` (`sm_80+` preflight), `qwen21 setup`, Apache-2.0 `LICENSE`, and full `README.md`.

### Changed
- Removed hardcoded local paths across `src/` in favor of relative resolution and `QWEN21_ROOT`.
- Verified end-to-end on Python 3.12 + PyTorch `2.15.0+cu134` + Triton `3.9.0` (`10/10` tests passing, `0.0 MiB` swap).
- Removed persistent history gallery from Web Studio for clean stateless local runs and lean idle memory (`libc.malloc_trim(0)`).

## [0.1.0] - 2026-12-10
- Initial `sm_86` INT8 ConvRot-256 Triton engine, 3-tier NVMe `O_DIRECT` block streamer, streaming Qwen3-VL-8B text encoder, tiled RGBA VAE decoder, Pareto presets, `qwen21` CLI, and FastAPI Web Studio.
