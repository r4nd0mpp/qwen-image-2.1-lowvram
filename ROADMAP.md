# Qwen-Image-2.1 Low-VRAM Research & Engineering Roadmap

**Current Baseline (`v0.2.2`, CUDA 13.4 / PyTorch 2.15 / Triton 3.9, RTX 3050 Laptop 4 GB):**
- `1024 × 1024` NF4 32-block step: **`2.559 s`** (`79.96 ms/blk`, `96%` NVMe overlap)
- 6-pass `fast` denoise: **`16.5 s`** | Peak DiT VRAM: **`1,326 MiB` (`1.29 GiB`)** | Swap: **`0.0 MiB`**
- Silicon floor (`sm_86` INT8 GEMM `1,262 ms` + BF16 FlashAttention-2 `623 ms`): **`1.885 s/step`**

---

## Track A — CUDA 13.4 / Triton 3.9 Kernel Frontier (Breaking the `sm_86` Wall)

### Milestone 1 (`v0.3.0`) — Fused `sm_86` INT8 GEMM + BF16 Epilogue [DONE]
- **Goal:** Eliminate the `199.3 ms/step` INT32 VRAM round-trip (`torch._int_mm` → `_dequant_i32_epilogue_kernel`) and the `~200 MiB` INT32 MLP scratch tensor.
- **Method:**
  1. Benchmark pure Triton 3.9 `tl.dot(int8, int8, out_dtype=tl.int32)` with register-fused `xs * ws → BF16` epilogue.
  2. If Triton trails CUTLASS on `[4160, 4096] × [4096, 12288]`, build an optional CUDA 13.4 / CUTLASS C++ extension (`sm_80`/`sm_86`) with automatic fallback to Triton.
- **Success Gate:** `cos = 1.000000`, step time **`<= 2.35 s`** (`-200 ms/step`), peak DiT VRAM **`<= 1.15 GiB`**, `0.0 MiB` swap.

### Milestone 2 (`v0.4.0`) — INT8 FlashAttention (SageAttention-Style on `sm_86`) [DONE]
- **Goal:** Move the `623 ms/step` BF16 attention onto `sm_86` INT8 Tensor Cores (`2×` throughput over BF16).
- **Method:** Per-block INT8 `Q·K^T` quantization with `K`-channel smoothing in a custom Triton 3.9 / CUDA kernel, preserving BF16 `P·V` accuracy and Prefix KV Cache support.
- **Success Gate:** Step time **`<= 2.10 s`** (`-200 to -250 ms/step`), 10-prompt eval **`SSIM >= 0.98`** vs. BF16 SDPA, **`100%` OCR**, `0.0 MiB` swap.

### Milestone 3 (`v0.5.0`) — Native `sm_86` `W4A4` INT4 Tensor Cores + SVDQuant Residual [DONE]
- **Goal:** Break *below* the `1.26 s` INT8 GEMM silicon floor using Ampere's native `mma.sync.aligned.m16n8k64.s32.s4.s4.s32` (`2×` INT8 throughput).
- **Method:**
  1. Offline rank-32 SVD decomposition of DiT weights (`W ≈ W_int4 + U·V`, Nunchaku/SVDQuant style) to absorb activation outliers.
  2. Custom CUDA 13.4 / CUTLASS `W4A4` INT4 Tensor-Core GEMM + fused BF16 low-rank residual branch.
- **Success Gate:** Step time **`<= 1.65 s`** (**`~10 s`** 6-pass `1024²` denoise), 10-prompt **`SSIM >= 0.92`**, `100%` OCR, **`<= 1.2 GiB`** VRAM.

---

## Track B — Algorithmic Acceleration (Orthogonal to Kernels)

### Milestone 4 (`v0.6.0`) — Dynamic Residual Caching (TeaCache) & `768 × 768` Fast Preview `[DONE]`
- **Delivered:** Zero-block AdaLN input-delta TeaCache sampler (`src/teacache.py::sample_turbo_teacache`) with damped 1st-order Taylor velocity prediction (`taylor_damp=0.5`, `warmup_steps=2`, `max_consec_skips=1`), wired as `--preset teacache` (`1024 × 1024`) and `--preset preview` (`768 × 768`) in CLI & Web Studio, plus 4 unit tests (`tests/test_teacache.py`, `19/19` passing).
- **Verified Results (`w4a4` Hybrid, RTX 3050 4 GB, `0.0 MiB` swap):**
  - `teacache` (`1024 × 1024`): **`10.91 s`** (`5/8` passes, `skip=[2,4,6]`), **`SSIM = 0.9414`**, `PSNR = 18.70 dB`, `1,235 MiB` VRAM, crisp OCR (`ARCHITECTURAL ACOUSTICS`).
  - `preview` (`768 × 768`): **`7.34 s`** (`4/5` passes, `skip=[2]`), **`1,009 MiB` (`0.99 GiB` sub-1 GiB VRAM)**, crisp OCR.

---

## Track C — Model Capabilities & Public Release Polish

### Milestone 5 (`v0.7.0`) — Non-Turbo Base Schedule + True Vision-Encoder TI2I Editing `[DONE]`
- **Configurable `20–50` Step Shifted FlowMatch Schedule (`src/scheduler.py::build_shifted_sigmas`):** Resolution-aware dynamic exponential time-shifting (`base_shift=0.5`, `max_shift=0.9`, `shift_terminal=None`) + CFG norm-rescaling slider (`--steps`, `--cfg-rescale`) wired into CLI and Web Studio.
- **True Qwen3-VL Vision-Encoder TI2I (`src/vision_encoder.py`, `src/text_encoder.py::encode_prompt_ti2i`):** Pure PIL/PyTorch preprocessor (zero `torchvision`), loads all 351 BF16 `model.visual.*` tensors (`1,163.2 MiB` peak VRAM), extracts `image_embeds` + 3 DeepStack tensors, immediately unloads the vision tower, and streams all 36 ConvRot-INT8 text layers with exact 3D interleaved M-RoPE + DeepStack injection at layers `0, 1, 2`.
- **Verified End-to-End (`w4a4` Hybrid, RTX 3050 4 GB, `0.0 MiB` swap, `24/24` tests passing):** Vision+text TI2I encode **`11.52 s` cold / `0.002 s` cached** (`1,163.2 MiB` VRAM); `768 × 768` semantic edit denoise **`6.65 s`** (`1,085.8 MiB` DiT VRAM, `0.0 MiB` swap).

### Milestone 6 (`v1.0.0`) — Multi-GPU Validation & Public Release
- Test & publish verified benchmarks across `sm_80` (A100/RTX 30xx), `sm_86` (RTX 3050–3090), `sm_89` (RTX 40xx), and `sm_120` (RTX 50xx).
- Automated CI (unit tests + portable path checks) and PyPI / GitHub wheel release.
