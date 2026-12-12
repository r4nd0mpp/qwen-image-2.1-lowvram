# Changelog

## [0.7.1] - 2026-12-12

### Web Studio Live Progress & CFG Reset Fix
- Added live stage & step progress reporting (`GET /api/progress` + `progress_cb` across all samplers and `src/cli.py`), displaying a real-time progress bar, stage/step counter (`Encoding prompt` → `Denoising step i/N (TeaCache skip)` → `Decoding VAE`), and elapsed timer in Web Studio.
- Fixed browser form-cache bug where `CFG` could stay stuck at `2.5` (silently triggering 16-pass CFG and bypassing TeaCache) by adding `autocomplete="off"`, resetting `CFG` to `1.0` on load, and labeling `1.0 = Turbo fast`.

## [0.7.0] - 2026-12-12

### Model Capabilities (Milestone 5 — Shifted Base Schedule + True Qwen3-VL Vision TI2I)
- **True Qwen3-VL Vision-Encoder TI2I (`src/vision_encoder.py`, `src/text_encoder.py::encode_prompt_ti2i`):**
  - Pure PIL + PyTorch Qwen3-VL image preprocessor (`preprocess_qwen3vl_image`, zero `torchvision` dependency) with smart `32`-multiple resizing and `[-1, 1]` normalization.
  - Loads all 351 BF16 `model.visual.*` tensors directly from `qwen3vl_8b_int8_convrot.safetensors` (`1,163.2 MiB` peak VRAM), computes `image_embeds` + 3 DeepStack feature tensors, and immediately frees VRAM before 36-layer text streaming.
  - Implements exact Qwen3-VL `PROMPT_TEMPLATE_TI2I`, 3D interleaved M-RoPE (`Qwen3VLTextRotaryEmbedding`), and DeepStack injection at text layers `0, 1, 2`, with persistent disk caching (`outputs/prompt_cache/`).
- **Configurable `20–50` Step Shifted FlowMatch Schedule (`src/scheduler.py::build_shifted_sigmas`):**
  - Exact resolution-aware dynamic exponential time-shifting (`mu` interpolated from `base_shift=0.5` to `max_shift=0.9`, `shift_terminal=None`) plus CFG norm-rescaling (`--steps`, `--cfg-rescale`) wired into CLI and Web Studio.
- **Fixes & Tests:**
  - Fixed 5D `init_latents` flattening in `src/teacache.py` for Img2Img + TeaCache, and changed `src/svdquant_arena.py` to copy `dit_resident_bf16.pt` instead of symlinking.
  - Added 5 new tests in `tests/test_v070_ti2i_scheduler.py` (**`24/24` tests passing**).

## [0.6.1] - 2026-12-11

### Web Studio UI Polish
- Added **`w4a4`** (W4A4 Hybrid, `~10.9 s` TeaCache, `1.2 GiB`) and **`w4a4_full`** (`< 1.0 GiB` VRAM) to the Web Studio Precision selector in `src/web_demo.py`.
- Updated Web Studio defaults to **`preset=teacache`** and auto-selected **`precision=w4a4`** when the W4A4 SVDQuant arena is ready, plus updated hardware status badge and quick-fill sample presets.

## [0.6.0] - 2026-12-11

### Performance & UX (Milestone 4 — Dynamic TeaCache + `768 × 768` Fast Preview)
- **Zero-Block Dynamic TeaCache Sampler (`src/teacache.py::sample_turbo_teacache`):**
  - Computes the resident-only AdaLN-modulated input `h_mod0` (`~0.3 ms`, `0.0 MB` NVMe I/O) at each step and dynamically skips all 32 NVMe-streamed DiT blocks when cumulative relative L1 delta stays below `teacache_thresh` (strictly preserving warmup steps, final detail/OCR step, and `max_consec_skips=1`).
  - Uses **damped 1st-order Taylor velocity prediction** (`taylor_damp=0.5`) on skipped steps, eliminating step-1 slope overshoot (`SSIM 0.9414` vs `0.9252` at `0.0` reuse and `0.9112` at `1.0` undamped Taylor).
- **New Presets (`src/auto_config.py`, `src/cli.py`, `src/web_demo.py`):**
  - `--preset teacache` (`1024 × 1024`, `w4a4` Hybrid): **`10.91 s`** (`5/8` passes, `-36.0%` vs 8-step `17.05 s`), **`SSIM = 0.9414`**, `PSNR = 18.70 dB`, `1,235 MiB` VRAM, crisp OCR.
  - `--preset preview` (`768 × 768`, 5-step schedule, `w4a4` Hybrid): **`7.34 s`** (`4/5` passes), **`1,009 MiB` (`0.99 GiB` sub-1 GiB VRAM)**, crisp OCR.
- **Testing & Documentation:**
  - Added `tests/test_teacache.py` (4 CPU/CUDA unit tests covering zero-threshold, warmup/final-step invariants, exact linear-velocity Taylor extrapolation, and dynamic delta skipping; **`19/19` tests passing**).
  - Cleaned and streamlined `README.md` for concise, publication-grade readability.

## [0.5.0] - 2026-12-11

### Performance & Memory (Milestone 3 — Native `sm_86` `W4A4` INT4 Tensor Cores + SVDQuant)
- **Self-Contained NVRTC `sm_86` `W4A4` INT4 Tensor-Core GEMM (`src/w4a4_kernel.py::w4a4_gemm_bf16`):**
  - Compiles PTX `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` + 3-stage `cp.async` + XOR-swizzled `ldmatrix.x4` + register-fused BF16 epilogue directly to native CUBIN via PyTorch's bundled `libnvrtc.so.13` (cached in `~/.cache/qwen21_cuda/`, **zero `nvcc` or CUTLASS install required**).
  - Hits **`81.8 TOPS`** on RTX 3050 Laptop (`1.53–1.59×` faster than CUTLASS `torch._int_mm`: `2.21 ms` attn, `6.32 ms` MLP gate/proj, `5.08 ms` MLP out; `126` regs/thread, `0` spills).
- **Fused ConvRot-256 + RMS-Clipped Signed INT4 Quantization (`src/w4a4_kernel.py::quantize_convrot_256_s4`):**
  - Exploits orthogonality of regular Hadamard `H_256` (`||x H||_2 == ||x||_2`) to compute per-token RMS scaling + ConvRot-256 rotation + 2-nibble `uint8` packing in one Triton 3.9 kernel (`1.33 ms` for `4128 × 4096`, `cos = 1.000000` vs reference).
- **Offline Rank-32 SVDQuant Arena Builder (`src/svdquant_arena.py`):**
  - Decomposes ConvRot-256 weights via GPU `torch.svd_lowrank(q=48, niter=4)` in ~24–34 s, un-rotates `V_r` offline (`V_unrot = V_rot @ H_256^T`) so inference adds `(X @ V^T) @ U^T` directly from BF16 activations, and applies per-row MSE-optimal INT4 clipping.
  - Supports `--mode hybrid` (default: `W4A4 + SVD32` on `img_mlp.gate_layer`/`proj`, `NF4-g128 -> INT8` on `attn.*` & sparse SwiGLU `img_mlp.out`) and `--mode full` (all 7 layers `W4A4 + SVD32`).
- **Verified `1024 × 1024` Results (RTX 3050 4 GB, `0.0 MiB` swap, `15/15` tests passing):**
  - **Hybrid (`--precision w4a4`, default):** **`1.974 s/step` RAM (`-29.6%` vs `v0.2.0`)** / **`2.116 s/step` NVMe** (`13.69 s` 6-pass denoise), **`1,179 MiB` (`1.15 GiB`)** VRAM, **`PSNR = 25.38 dB`**, **`SSIM = 0.9675`**, crisp OCR.
  - **Full (`--precision w4a4_full`):** **`1.796 s/step` RAM (`-35.9%` vs `v0.2.0`)** / **`2.084 s/step` NVMe** (`12.51 s` 6-pass denoise), **`962–990 MiB` (`0.94–0.97 GiB` sub-1 GiB VRAM!)**, **`SSIM = 0.9273`**.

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
