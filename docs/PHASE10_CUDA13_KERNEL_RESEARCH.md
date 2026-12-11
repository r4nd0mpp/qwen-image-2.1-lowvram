# Phase 10: CUDA 13.4 / Triton 3.9 Kernel Profiling & Optimization Research

**Date:** 2026-12-11  
**Host:** `sqex` — NVIDIA GeForce RTX 3050 Laptop (`sm_86`, 3,790 MiB usable VRAM), AMD Ryzen 7 6800HS, 14.88 GiB RAM, Micron 2400 NVMe  
**Stack:** Python `3.12.16` · PyTorch `2.15.0+cu134` · CUDA `13.4` · Triton `3.9.0`  
**Script:** `benchmarks/bench_cuda_profile_nf4.py`  
**Raw Data:** `outputs/cuda_research/phase10_cu134_profile.json`

---

## 1. Key Discovery: NVMe Streaming Is Already 96% Hidden

Benchmarking a full 32-block `1024 × 1024` NF4 DiT step (`models/arena_dit_nf4/dit_blocks_nf4_manifest.json`) with `ram_cache_blocks=0` (100% NVMe `O_DIRECT`) vs. `ram_cache_blocks=32` (100% RAM-resident, zero disk I/O):

| Mode | Step Wall Time | Per-Block Time | Peak VRAM | Delta vs. RAM |
|---|---:|---:|---:|---:|
| **NVMe `O_DIRECT` (`ram_cache_blocks=0`)** | **`2.913 s`** | `91.03 ms/blk` | `1,494.9 MiB` | `+0.110 s` (`+3.8%`) |
| **100% RAM-Cached (`ram_cache_blocks=32`)** | **`2.803 s`** | `87.61 ms/blk` | `1,494.9 MiB` | baseline |

**Conclusion:** Our 3-tier NVMe `O_DIRECT` ring streamer overlaps **~96% of disk I/O** behind GPU compute. Further speedups must come from **CUDA/Triton kernel optimization**, not RAM caching.

---

## 2. Exact Per-Step CUDA Kernel Breakdown (`1024 × 1024`, 32 Blocks)

Measured via `torch.profiler` (`ProfilerActivity.CUDA`) on one full 32-block NF4 step (`2,803 ms` compute-bound baseline):

| CUDA Kernel / Op | Calls / Step | GPU Time | Share of `2.80 s` Step | Optimization Potential |
|---|---:|---:|---:|---|
| `cutlass_80_tensorop_i16832gemm_s8` (`_int_mm`) | 224 | `1,363.0 ms` | **48.6%** | Near `sm_86` INT8 tensor-core ceiling |
| `pytorch_flash::flash_fwd_kernel` (SDPA) | 32 | `629.0 ms` | **22.4%** | Hardware-bound on `4,160` tokens |
| `Memcpy HtoD (Pinned -> Device)` | 32 | `395.9 ms` | *(overlapped)* | Overlapped on async copy stream |
| `_dequant_i32_epilogue_kernel` (Triton) | 224 | **`211.7 ms`** | **7.6%** | **High** — vectorize / fuse with bias & residual |
| Non-H2D `aten::copy_` & `converting_copy_kernel` | 492 | **`~158.0 ms`** | **5.6%** | **High** — eliminate FP32↔BF16 & layout copies |
| `aten::mul` (RoPE / modulation / scaling) | 196 | **`146.6 ms`** | **5.2%** | **High** — fuse QK-Norm + 3D RoPE in 1 Triton kernel |
| `_convrot256_amax_kernel` (Triton) | 128 | `85.1 ms` | **3.0%** | **Medium** — fuse with AdaLN-Zero modulation |
| `_unpack_nf4_to_int8_kernel` (Triton) | 224 | `72.0 ms` | **2.6%** | Already `0.32 ms/call`; low ROI vs. above |

### Hard Roofline Summary
- **Irreducible `sm_86` silicon floor (INT8 GEMM + FlashAttention-2):** `1,363.0 + 629.0 = 1,992 ms` (**`~1.99 s/step`**).
- **Reducible CUDA overhead currently paying:** `2,803 - 1,992 = 811 ms/step` (**`~29%` of step time**).
- **Highest-ROI targets (in order):**
  1. **Fused QK-Norm + 3D RoPE + BHSD Transpose Triton Kernel** — targets `aten::mul` (`146.6 ms`) + `converting_copy_kernel` (`72.2 ms`) + transpose copies (`~85 ms`) → est. **`~200–250 ms/step`** saved.
  2. **Optimized / Fused `_dequant_i32_epilogue_kernel`** — targets `211.7 ms` (224 calls) via vectorized 128-bit loads/stores and fused residual/bias → est. **`~80–120 ms/step`** saved.
  3. **Fused `AdaLN-Zero + ConvRot-256 + INT8 Quant` Kernel** — eliminates intermediate `[S, 4096]` BF16 write/read before QKV & MLP → est. **`~60–90 ms/step`** saved.

---

## 3. Optimization Implemented: Fused QK-Norm + 3D RoPE + BHSD Transpose (`v0.2.1`)

### Kernel Design (`src/fused_ops.py::fused_rmsnorm_rope_bhsd`)
- **Problem:** Unfused `rms_norm` + `apply_rotary_emb_complex` + `.transpose(1, 2)` performed 2× FP32↔BF16 round-trips, complex view/multiply, and non-contiguous transpose copies for both Q and K across all 32 blocks (`~600 MB/block` VRAM traffic, `389.3 ms` isolated across 64 calls).
- **Solution:** Single register-fused Triton 3.9 kernel (`_fused_rmsnorm_rope_bhsd_kernel`) loading `[S, H, D]` BF16 once, computing RMSNorm + complex 3D RoPE in FP32 registers, and writing contiguous `[1, H, S, D]` BF16 directly in FlashAttention-2 layout.
- **Microbenchmark (64 calls = 1 full 32-block step, `S=4160, H=32, D=128`):**
  - **Reference:** `389.29 ms` → **Fused:** **`49.01 ms`** (**`7.94×` speedup**, `-340.28 ms/step`)
  - **Numerical fidelity:** `cosine_similarity = 0.9999962`, `mean_abs = 0.000973` (skipping redundant FP32→BF16→FP32 double-rounding).
- **Note on `_dequant_i32_epilogue_kernel`:** Microbenchmarking tile sizes `(BM, BN, warps)` on `[4160, 4096]` measured **`183.5 GB/s`** out of the RTX 3050 Laptop's `192 GB/s` GDDR6 peak (**95.6% bandwidth saturation**), confirming it is already memory-bandwidth-optimal.

### End-to-End Before vs. After (`1024 × 1024` NF4, `PyTorch 2.15.0+cu134`, `Triton 3.9.0`)

| Metric | Baseline (`v0.2.0`) | After Fused QK-Norm+RoPE (`v0.2.1`) | Delta |
|---|---:|---:|---:|
| **32-block step (NVMe `ram_cache=0`)** | `2.913 s` (`91.03 ms/blk`) | **`2.592 s`** (`80.99 ms/blk`) | **`-321 ms/step` (`11.0%` faster)** |
| **32-block step (RAM `ram_cache=32`)** | `2.803 s` (`87.61 ms/blk`) | **`2.478 s`** (`77.44 ms/blk`) | **`-325 ms/step` (`11.6%` faster)** |
| **Non-H2D `aten::copy_` calls / step** | `492` (`~158 ms`) | **`174`** (`~14.4 ms`) | **`-90.9%` copy time** |
| **`other_cuda` bucket / step** | `526.73 ms` | **`14.67 ms`** | **`-97.2%`** |
| **End-to-end 6-pass `fast` denoise** | `18.422 s` | **`16.479 s`** | **`-1.943 s` (`10.5%` faster)** |
| **Peak DiT VRAM / Swap** | `1,517 MiB` / `0.0 MiB` | `1,521 MiB` / `0.0 MiB` | Neutral (`0.0 MiB` swap) |

---

## 4. Optimization #2: Fused SwiGLU + ConvRot-256 (`v0.2.2`)

### Kernel Design (`src/convrot_int8.py::_swiglu_convrot256_amax_kernel`)
- **Problem:** In the MLP sublayer (`K = 12,288`), `_swiglu_kernel` (`53.2 ms/step`) materialized a `102 MiB` `[S, 12288]` BF16 activation tensor in global VRAM, which `_convrot256_amax_kernel` immediately read back (`~6.5 GB/step` wasted traffic + `~196 MiB` peak VRAM overhead).
- **Solution:** Fused `SiLU(g) * p` directly into the `16 × 16` Tensor-Core Hadamard-256 rotation loop (`quantize_swiglu_convrot_256`), deleting `g_out` and `p_out` immediately after quantization.
- **Microbenchmark (32 calls = 1 step, `S=4160, K=12288`):**
  - **Reference:** `125.38 ms` → **Fused:** **`82.88 ms`** (**`1.51×` faster**, `-42.50 ms/step`)
  - **Numerical fidelity:** **`cosine_similarity = 1.0000000`** (bit-exact match).
- **Note on AdaLN + ConvRot fusion (`K = 4096`):** Microbenchmarked at `66.31 ms → 65.89 ms` (`-0.42 ms/step`) because RMSNorm requires two passes over `h`; skipped to keep code clean.

### Full Phase 10 Progression (`1024 × 1024` NF4, `PyTorch 2.15.0+cu134`, `Triton 3.9.0`)

| Version | Key Kernel Change | 32-Blk Step (NVMe) | 32-Blk Step (RAM) | Peak DiT VRAM | 6-Pass Denoise |
|---|---|---:|---:|---:|---:|
| `v0.2.0` | Baseline (CUDA 13.4) | `2.913 s` | `2.803 s` | `1,495 MiB` (end-to-end `1,517 MiB`) | `18.42 s` |
| `v0.2.1` | + Fused QK-Norm + 3D RoPE + BHSD | `2.592 s` | `2.478 s` | `1,498 MiB` (end-to-end `1,521 MiB`) | `16.48 s` |
| **`v0.2.2`** | **+ Fused SwiGLU + ConvRot-256** | **`2.559 s`** (`-12.2%`) | **`2.453 s`** (`-12.5%`) | **`1,302 MiB`** (end-to-end **`1,326 MiB`**, `-196 MiB`) | **`16.59 s`** |

**Kernel Purity Check:** Every single kernel in the Top 12 CUDA ops is now either CUTLASS INT8 Tensor Cores (`1,262 ms`), FlashAttention-2 (`623 ms`), async H2D (`277 ms`), or one of our custom Triton 3.9 kernels (`_dequant_i32_epilogue`, `_unpack_nf4_to_int8`, `_quantize_rows_i8`, `_swiglu_convrot256_amax`, `_fused_rmsnorm_rope_bhsd`, `_convrot256_amax`). Remaining `other_cuda` overhead across all 32 blocks is **`14.68 ms` (`0.6%`)**.

---

## 5. Optimization #3: Hybrid Fused `sm_86` INT8 GEMM + BF16 Epilogue (`v0.3.0`, Milestone 1)

### Kernel Design (`src/convrot_int8.py::_fused_int8_gemm_bf16_kernel`)
- **Problem:** `torch._int_mm` materialized full `[M, N]` `INT32` accumulator matrices (`204 MiB` for `[4160, 12288]` MLP `gate`/`proj`), forcing `_dequant_i32_epilogue_kernel` to read them back (`199.3 ms/step`).
- **Solution:** Pure Triton 3.9 `tl.dot(int8, int8, out_dtype=tl.int32)` (`BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_SIZE_M=8, num_warps=8, num_stages=3`) with register-fused `xs * ws → BF16` epilogue and **hybrid shape dispatch**:
  - `N >= K` (`Q/K/V/Out` + `MLP gate/proj`, 160/224 calls/step) → **Triton fused** (beats CUTLASS+dequant on `N >= K` and eliminates the `204 MiB` `INT32` buffer).
  - `N < K` (`MLP down` `[4160, 12288] × [4096, 12288]`, 64/224 calls/step) → `torch._int_mm` (keeps CUTLASS's `256×128` large-K advantage).
- **Exactness:** **`max_abs_diff = 0.000000`** (bit-exact match to `torch._int_mm + _dequant_i32_epilogue_kernel`, verified in `tests/test_fused_kernels.py`).

### Full Phase 10 Progression (`1024 × 1024` NF4, `PyTorch 2.15.0+cu134`, `Triton 3.9.0`)

| Version | Kernel Milestone | 32-Blk Step (NVMe) | 32-Blk Step (RAM) | Peak DiT VRAM |
|---|---|---:|---:|---:|
| `v0.2.0` | Baseline (CUDA 13.4) | `2.913 s` | `2.803 s` | `1,495 MiB` (`1.46 GiB`) |
| `v0.2.1` | + Fused QK-Norm + 3D RoPE + BHSD | `2.592 s` | `2.478 s` | `1,498 MiB` (`1.46 GiB`) |
| `v0.2.2` | + Fused SwiGLU + ConvRot-256 | `2.559 s` | `2.453 s` | `1,302 MiB` (`1.27 GiB`) |
| **`v0.3.0`** | **+ Hybrid Fused INT8 GEMM + BF16 Epilogue** | **`2.498 s` (`-14.2%`)** | **`2.391 s` (`-14.7%`)** | **`1,106 MiB` (`1.08 GiB`, `-389 MiB`)** |

---

## 6. Optimization #4: SageAttention-Style INT8-QK FlashAttention (`v0.4.0`, Milestone 2)

### Kernel Design (`src/sage_attention.py::sage_attention_int8`)
- **Problem:** BF16 FlashAttention-2 (`634.5 ms/step`, 25% of step time) remained the single largest non-INT8 operation on `sm_86`.
- **Solution:** Pure Triton 3.9 INT8-QK / BF16-PV FlashAttention (`BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=2`) with:
  - Per-token INT8 quantization for `Q` (`_quant_per_token_i8_kernel`, zero scaling overhead inside the `K/V` loop).
  - Softmax-invariant channel-mean `K`-smoothing (`K_smooth = K - mean_s(K)`) + per-64-token-block INT8 quantization (`_quant_k_smooth_block_i8_kernel`).
  - `sm_80`/`sm_86` INT8 Tensor Core `Q @ K^T` (`tl.dot(int8, int8, out_dtype=int32)`) + online FP32 `exp2` softmax + BF16 `P @ V`.
  - Configurable via `QWEN21_ATTN_BACKEND=sage_int8|sdpa` (default `sage_int8`).
- **Quality Gate (`1024 × 1024`, seed `1001`, vs. BF16 FlashAttention-2):**
  - **Unit accuracy:** `cos = 0.9999323`, `mean_abs = 0.00023`.
  - **End-to-end image fidelity:** **`PSNR = 29.89 dB`, `SSIM = 0.9885`** (exceeds `0.98` gate), **`100%` OCR**.

### Full Phase 10 Progression (`1024 × 1024` NF4, `PyTorch 2.15.0+cu134`, `Triton 3.9.0`)

| Version | Kernel Milestone | 32-Blk Step (NVMe) | 32-Blk Step (RAM) | Peak DiT VRAM | 6-Pass Denoise |
|---|---|---:|---:|---:|---:|
| `v0.2.0` | Baseline (CUDA 13.4) | `2.913 s` | `2.803 s` | `1,495 MiB` | `18.42 s` |
| `v0.2.1` | + Fused QK-Norm + 3D RoPE + BHSD | `2.592 s` | `2.478 s` | `1,498 MiB` | `16.48 s` |
| `v0.2.2` | + Fused SwiGLU + ConvRot-256 | `2.559 s` | `2.453 s` | `1,302 MiB` | `16.59 s` |
| `v0.3.0` | + Hybrid Fused INT8 GEMM + BF16 Epilogue | `2.498 s` | `2.391 s` | `1,106 MiB` | `15.97 s` |
| **`v0.4.0`** | **+ SageAttention INT8-QK FlashAttention** | **`2.338 s` (`-19.7%`)** | **`2.232 s` (`-20.4%`)** | **`1,151 MiB` (`1.12 GiB`)** | **`15.33 s`** (`-3.09 s`) |

---

## Milestone 3 (`v0.5.0`): Native `sm_86` `W4A4` INT4 Tensor Cores + Rank-32 SVDQuant

### Architecture & Key Findings
1. **Zero-`nvcc` NVRTC `mma.sync.aligned.m16n8k64.s4` Kernel (`src/w4a4_kernel.py`):**
   - Compiled directly from inline CUDA C++ to native `sm_86` CUBIN via PyTorch's bundled `libnvrtc.so.13` and launched via `libcuda.so.1` (cached in `~/.cache/qwen21_cuda/`).
   - `BM=128, BN=128, BK=128`, 3-stage `cp.async.cg.shared.global` (`48 KB` dynamic smem → 2 CTAs/SM), XOR-swizzled `ldmatrix.x4`, single `__syncthreads()` per stage, `126` regs/thread, `0` spills.
   - Measured throughput on Qwen-Image-2.1 DiT shapes (`M=4128`):
     - `attn Q/K/V/O (4096×4096)`: `3.39 ms → 2.21 ms` (`62.7 TOPS`, `1.53×` vs CUTLASS `torch._int_mm`)
     - `mlp gate/proj (4096×12288)`: `9.90 ms → 6.32 ms` (`65.8 TOPS`, `1.57×`)
     - `mlp out (12288×4096)`: `8.09 ms → 5.08 ms` (`81.8 TOPS`, `1.59×`)
2. **MSE-Optimal Clipping + RMS Scaling Beats Group-256 at Zero Compute Cost:**
   - Inner-loop `g=256` FP32 scaling stalled the Tensor-Core pipe (`41–55 TOPS`), whereas pure INT32 accumulation (`w4a4_pc_s3_bf16`) hit `63–82 TOPS`.
   - Because ConvRot-256 rotates activations/weights into near-Gaussian distributions, offline per-row MSE clipping + per-token `RMS_CLIP = 3.5` raised per-channel `W4A4 + SVD32` layer cosine from `0.975–0.982` → `0.988–0.991` (matching `g=256` absmax with zero inner-loop FP32 ops).
3. **Typography OCR Ablation (`Hybrid` vs `Full`):**
   - **Full `W4A4 + SVD32` (all 7 layers):** `1.796 s/step` RAM / `2.084 s/step` NVMe (`12.51 s` 6-pass denoise), **`962–990 MiB` (sub-1 GiB!)** VRAM, `SSIM = 0.9273`, `PSNR = 20.79 dB` — fast and sub-1 GiB, but sparse asymmetric SwiGLU activations (`img_mlp.out`) and cross-attention projections soften small typography under `tesseract`.
   - **Hybrid `W4A4 + SVD32` (default — `img_mlp.gate_layer`/`proj` in `W4A4 + SVD32`, `attn.*` & `img_mlp.out` in `NF4-g128 → INT8`):** **`1.974 s/step` RAM (`-29.6%` vs `v0.2.0`)** / **`2.116 s/step` NVMe** (`13.69 s` 6-pass denoise), **`1,179 MiB` (`1.15 GiB`)** VRAM, **`PSNR = 25.38 dB`**, **`SSIM = 0.9675`**, crisp readable typography (`ARCHITECTURAL ACOUSTICS`).
   - Note: At `1.80–1.97 s/step` GPU compute, Micron 2400 NVMe `O_DIRECT` streaming (`113 MB/blk` at `~1.8 GB/s`) is now the primary wall-clock floor when `ram_cache_blocks=0`.


---

## Milestone 4 (`v0.6.0`): Dynamic TeaCache + `768 × 768` Fast Preview

### Input-Modulated Delta Calibration (`SAMPLE_SIGMAS_TURBO`, `1024 × 1024`, `w4a4` Hybrid)
Measuring relative L1 change of the resident-only AdaLN-modulated input `h_mod0 = AdaLN(img_in(x_t), t)` (`~0.3 ms`, `0.0 MB` NVMe I/O) across the 8 Turbo steps reveals a clear U-shaped velocity curve:
- Steps `2–5` (`sigma 0.954 → 0.845`) exhibit small `rel_l1(h_mod0)` (`0.066–0.109`) and small `rel_l1(v)` (`0.047–0.085`).
- Step `0 → 1` has large velocity shift (`rel_l1(v) = 0.2819`), and late steps `6–7` (`sigma 0.705 → 0.415`) carry high-frequency detail and OCR refinement.

### Damping Ablation (`1024 × 1024`, `5/8` passes `skip=[2, 4, 6]`, `warmup=2, max_consec=1`)
| `taylor_damp` | Mode | Denoise Time | Peak DiT VRAM | PSNR vs 8-step | SSIM vs 8-step | OCR (`ARCHITECTURAL ACOUSTICS`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.0` | Direct velocity reuse (`v = prev_v`) | `10.45 s` | `1,234 MiB` | `18.35 dB` | `0.9252` | Exact |
| **`0.5`** | **Damped 1st-order Taylor (Default)** | **`10.91 s`** | **`1,235 MiB`** | **`18.70 dB`** | **`0.9414`** | **Exact** |
| `1.0` | Undamped 1st-order Taylor | `10.45 s` | `1,235 MiB` | `17.78 dB` | `0.9112` | Exact |

### `768 × 768` Fast Preview (`--preset preview`)
- 5-step Turbo sub-schedule `[1.0, 0.95418, 0.89508, 0.704534, 0.414568]` with `teacache_thresh=0.14, warmup_steps=2, max_consec_skips=1, taylor_damp=0.5`: **`4/5` passes**, **`7.34 s` denoise**, **`1,009 MiB` (`0.99 GiB`) VRAM**, crisp OCR.
