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
