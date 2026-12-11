"""
Native sm_86+ W4A4 INT4 Tensor-Core GEMM & Fused ConvRot-256 INT4 Quantization.

Compiles PTX `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` directly to native
CUBIN via PyTorch's bundled `libnvrtc.so.13` and launches via `libcuda.so.1`
(zero `nvcc` or CUTLASS install required, on-disk CUBIN cache in `~/.cache/qwen21_cuda/`).
"""

import ctypes
import glob
import hashlib
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


_CUDA_W4A4_SRC = r'''
__device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void cp_async_cg_16(unsigned int smem_addr, const void* gmem_ptr, bool pred) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};\n" :: "r"(smem_addr));
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    unsigned int smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_s4(
    int& d0, int& d1, int& d2, int& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

// Per-token / Per-channel W4A4 GEMM with fused BF16 epilogue:
//   C_bf16[M, N] = (A_s4[M, K] @ B_s4[N, K]^T) * (Sa[M] * Sb[N])
// Tile: BM=128, BN=128, BK=128 (64 bytes/row), STAGES=3 (48 KB smem -> 2 CTAs/SM on sm_86).
// 8 warps (2x4 -> WM=64, WN=32), 126 regs/thread, 0 spills, single __syncthreads() per stage.
extern "C" __global__ void __launch_bounds__(256, 2) w4a4_pc_s3_bf16(
    const unsigned char* __restrict__ A,
    const unsigned char* __restrict__ B,
    const float* __restrict__ Sa,
    const float* __restrict__ Sb,
    unsigned short* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK_BYTES = 64;
    constexpr int STAGES = 3;
    extern __shared__ unsigned char smem[];

    int num_m = (M + BM - 1) >> 7;
    int num_n = (N + BN - 1) >> 7;
    int pid = blockIdx.x;
    int group_m = 8;
    int num_pid_in_group = group_m * num_n;
    int group_id = pid / num_pid_in_group;
    int first_m = group_id * group_m;
    int gs_m = min(num_m - first_m, group_m);
    int bm = first_m + (pid % gs_m);
    int bn = (pid % num_pid_in_group) / gs_m;

    int row_base = bm * BM;
    int col_base = bn * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp_id >> 2) * 64;
    int warp_n = (warp_id & 3) * 32;

    int K_bytes = K >> 1;
    int num_k_tiles = K >> 7;

    int cp_row0 = tid >> 2;
    int cp_row1 = cp_row0 + 64;
    int cp_chunk = tid & 3;
    int swz0 = cp_chunk ^ (cp_row0 & 3);
    int swz1 = cp_chunk ^ (cp_row1 & 3);

    unsigned int smem_base = smem_u32(smem);
    constexpr int STAGE_BYTES = 2 * BM * BK_BYTES;
    constexpr int B_OFFSET = BM * BK_BYTES;

    auto load_stage = [&](int stage, int kt) {
        unsigned int s_a = smem_base + stage * STAGE_BYTES;
        unsigned int s_b = s_a + B_OFFSET;
        int k_byte_off = kt * BK_BYTES + cp_chunk * 16;
        int gr0 = row_base + cp_row0, gr1 = row_base + cp_row1;
        cp_async_cg_16(s_a + cp_row0 * BK_BYTES + swz0 * 16, A + (long long)gr0 * K_bytes + k_byte_off, gr0 < M);
        cp_async_cg_16(s_a + cp_row1 * BK_BYTES + swz1 * 16, A + (long long)gr1 * K_bytes + k_byte_off, gr1 < M);
        int gc0 = col_base + cp_row0, gc1 = col_base + cp_row1;
        cp_async_cg_16(s_b + cp_row0 * BK_BYTES + swz0 * 16, B + (long long)gc0 * K_bytes + k_byte_off, gc0 < N);
        cp_async_cg_16(s_b + cp_row1 * BK_BYTES + swz1 * 16, B + (long long)gc1 * K_bytes + k_byte_off, gc1 < N);
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) load_stage(s, s);
    }

    int acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    int a_ld_row = (lane & 15);
    int a_ld_c_base = (lane >> 4);
    int b_ld_row = ((lane >> 4) << 3) + (lane & 7);
    int b_ld_c_base = ((lane >> 3) & 1);

    if (num_k_tiles > 1) cp_async_wait<STAGES - 2>();
    else cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int stage = kt % STAGES;
        unsigned int s_a = smem_base + stage * STAGE_BYTES;
        unsigned int s_b = s_a + B_OFFSET;

        unsigned int a_frag[2][4][4];
        unsigned int b_frag[2][4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warp_m + i * 16 + a_ld_row;
            int c = a_ld_c_base ^ (r & 3);
            ldmatrix_x4(a_frag[0][i][0], a_frag[0][i][1], a_frag[0][i][2], a_frag[0][i][3],
                        s_a + r * BK_BYTES + c * 16);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = warp_n + j * 16 + b_ld_row;
            int c = b_ld_c_base ^ (r & 3);
            ldmatrix_x4(b_frag[0][2*j][0], b_frag[0][2*j][1], b_frag[0][2*j+1][0], b_frag[0][2*j+1][1],
                        s_b + r * BK_BYTES + c * 16);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = warp_m + i * 16 + a_ld_row;
            int c = (2 + a_ld_c_base) ^ (r & 3);
            ldmatrix_x4(a_frag[1][i][0], a_frag[1][i][1], a_frag[1][i][2], a_frag[1][i][3],
                        s_a + r * BK_BYTES + c * 16);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = warp_n + j * 16 + b_ld_row;
            int c = (2 + b_ld_c_base) ^ (r & 3);
            ldmatrix_x4(b_frag[1][2*j][0], b_frag[1][2*j][1], b_frag[1][2*j+1][0], b_frag[1][2*j+1][1],
                        s_b + r * BK_BYTES + c * 16);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_s4(
                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                    a_frag[0][i][0], a_frag[0][i][1], a_frag[0][i][2], a_frag[0][i][3],
                    b_frag[0][j][0], b_frag[0][j][1],
                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]
                );
            }
        }

        int next_kt = kt + STAGES - 1;
        if (next_kt < num_k_tiles) {
            load_stage(next_kt % STAGES, next_kt);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_s4(
                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                    a_frag[1][i][0], a_frag[1][i][1], a_frag[1][i][2], a_frag[1][i][3],
                    b_frag[1][j][0], b_frag[1][j][1],
                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]
                );
            }
        }

        if (kt + 1 < num_k_tiles) {
            if (next_kt < num_k_tiles) cp_async_wait<STAGES - 2>();
            else cp_async_wait<0>();
            __syncthreads();
        }
    }

    int group_id_lane = lane >> 2;
    int tid_in_group = lane & 3;
    float sa0[4], sa1[4], sb0[4], sb1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = row_base + warp_m + i * 16 + group_id_lane;
        int r1 = r0 + 8;
        sa0[i] = (r0 < M) ? Sa[r0] : 0.0f;
        sa1[i] = (r1 < M) ? Sa[r1] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = col_base + warp_n + j * 8 + tid_in_group * 2;
        sb0[j] = (c0 < N) ? Sb[c0] : 0.0f;
        sb1[j] = (c0 + 1 < N) ? Sb[c0 + 1] : 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = row_base + warp_m + i * 16 + group_id_lane;
        int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = col_base + warp_n + j * 8 + tid_in_group * 2;
            if (c0 + 1 < N) {
                if (r0 < M) {
                    unsigned int packed = ((unsigned int)f32_to_bf16((float)acc[i][j][0] * sa0[i] * sb0[j])) |
                                          (((unsigned int)f32_to_bf16((float)acc[i][j][1] * sa0[i] * sb1[j])) << 16);
                    *reinterpret_cast<unsigned int*>(C + (long long)r0 * N + c0) = packed;
                }
                if (r1 < M) {
                    unsigned int packed = ((unsigned int)f32_to_bf16((float)acc[i][j][2] * sa1[i] * sb0[j])) |
                                          (((unsigned int)f32_to_bf16((float)acc[i][j][3] * sa1[i] * sb1[j])) << 16);
                    *reinterpret_cast<unsigned int*>(C + (long long)r1 * N + c0) = packed;
                }
            }
        }
    }
}
'''


def _find_libnvrtc() -> str:
    # Search in current Python environment's nvidia/cu13 or nvidia/cuda_nvrtc first
    prefixes = [sys.prefix, os.path.dirname(os.path.dirname(torch.__file__))]
    for base in prefixes:
        for pat in [
            os.path.join(base, "**", "libnvrtc.so.13"),
            os.path.join(base, "**", "libnvrtc.so.12"),
            os.path.join(base, "**", "libnvrtc.so*"),
        ]:
            hits = sorted(glob.glob(pat, recursive=True))
            if hits:
                return hits[0]
    return "libnvrtc.so"


class _W4A4Module:
    def __init__(self):
        self._cuda = None
        self._mod = None
        self._fn = None
        self._smem_bytes = 3 * 16384

    def _ensure_loaded(self):
        if self._fn is not None:
            return
        torch.cuda.init()
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        src_hash = hashlib.sha256(_CUDA_W4A4_SRC.encode()).hexdigest()[:16]
        cache_dir = Path.home() / ".cache" / "qwen21_cuda"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cubin_path = cache_dir / f"w4a4_pc_s3_{arch}_{src_hash}.cubin"

        if cubin_path.exists():
            cubin_bytes = cubin_path.read_bytes()
        else:
            nvrtc = ctypes.CDLL(_find_libnvrtc())
            prog = ctypes.c_void_p()
            if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _CUDA_W4A4_SRC.encode(), b"w4a4_pc_s3.cu", 0, None, None) != 0:
                raise RuntimeError("nvrtcCreateProgram failed")
            opts = (ctypes.c_char_p * 3)(f"--gpu-architecture={arch}".encode(), b"--use_fast_math", b"-std=c++17")
            rc = nvrtc.nvrtcCompileProgram(prog, 3, opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                buf = ctypes.create_string_buffer(max(1, log_sz.value))
                nvrtc.nvrtcGetProgramLog(prog, buf)
                raise RuntimeError(f"NVRTC compile failed ({rc}):\n{buf.value.decode()}")
            cubin_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
            cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
            nvrtc.nvrtcGetCUBIN(prog, cubin_buf)
            cubin_bytes = cubin_buf.raw
            cubin_path.write_bytes(cubin_bytes)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self._cuda = ctypes.CDLL("libcuda.so.1")
        mod = ctypes.c_void_p()
        fn = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadData(ctypes.byref(mod), cubin_bytes)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {rc}")
        rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"w4a4_pc_s3_bf16")
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction failed: {rc}")
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        rc = self._cuda.cuFuncSetAttribute(fn, 8, self._smem_bytes)
        if rc != 0:
            raise RuntimeError(f"cuFuncSetAttribute failed: {rc}")
        self._mod = mod
        self._fn = fn

    def gemm(
        self,
        a_s4: torch.Tensor,
        b_s4: torch.Tensor,
        sa: torch.Tensor,
        sb: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._ensure_loaded()
        M = a_s4.shape[0]
        N = b_s4.shape[0]
        K = a_s4.shape[1] * 2
        if out is None:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=a_s4.device)
        grid = ((M + 127) // 128) * ((N + 127) // 128)
        a_ptr = ctypes.c_uint64(a_s4.data_ptr())
        b_ptr = ctypes.c_uint64(b_s4.data_ptr())
        sa_ptr = ctypes.c_uint64(sa.data_ptr())
        sb_ptr = ctypes.c_uint64(sb.data_ptr())
        c_ptr = ctypes.c_uint64(out.data_ptr())
        m_i = ctypes.c_int(M)
        n_i = ctypes.c_int(N)
        k_i = ctypes.c_int(K)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(a_ptr), ctypes.addressof(b_ptr),
            ctypes.addressof(sa_ptr), ctypes.addressof(sb_ptr),
            ctypes.addressof(c_ptr),
            ctypes.addressof(m_i), ctypes.addressof(n_i), ctypes.addressof(k_i),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self._cuda.cuLaunchKernel(self._fn, grid, 1, 1, 256, 1, 1, self._smem_bytes, stream, args, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(w4a4_pc_s3_bf16) failed: {rc}")
        return out


_W4A4_SINGLETON = _W4A4Module()


def w4a4_gemm_bf16(
    a_s4: torch.Tensor,
    b_s4: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Native sm_86+ INT4 Tensor-Core GEMM: (a_s4 @ b_s4.T) * (sa[:, None] * sb[None, :]) -> BF16."""
    return _W4A4_SINGLETON.gemm(a_s4, b_s4, sa, sb, out=out)


@triton.jit
def _convrot256_quant_s4_kernel(
    x_ptr,
    h16_ptr,
    out_s4_ptr,
    out_scale_ptr,
    M,
    K: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    RMS_CLIP: tl.constexpr,
    stride_xm,
    stride_om,
):
    """Fused ConvRot-256 (H_16 ⊗ H_16) + RMS-optimal per-token INT4 quantization + 2-nibble uint8 pack."""
    row = tl.program_id(0)
    if row >= M:
        return

    # Load 16x16 Hadamard matrix once
    offs16 = tl.arange(0, 16)
    H = tl.load(h16_ptr + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)

    # Pass 1: compute row RMS (note: orthogonal H_256 preserves L2 norm EXACTLY, so ||x H||_2 == ||x||_2!)
    # That means we can compute row RMS directly from raw x BEFORE rotating, then rotate & pack in ONE pass!!
    sum_sq = 0.0
    for b in range(N_BLOCKS):
        offs = b * 256 + tl.arange(0, 256)
        v = tl.load(x_ptr + row * stride_xm + offs).to(tl.float32)
        sum_sq += tl.sum(v * v, axis=0)
    rms = tl.sqrt(sum_sq / K)
    scale = tl.maximum(rms * RMS_CLIP / 7.0, 1e-8)
    inv_scale = 1.0 / scale
    tl.store(out_scale_ptr + row, scale)

    # Pass 2: ConvRot-256 (H_16 @ X_16x16 @ H_16) + round/clamp [-8, 7] + pack pairs into uint8!
    offs_pair = tl.arange(0, 128)
    for b in range(N_BLOCKS):
        base = row * stride_xm + b * 256
        x2d = tl.load(x_ptr + base + offs16[:, None] * 16 + offs16[None, :]).to(tl.float32)
        y2d = tl.dot(H, x2d, allow_tf32=False)
        y2d = tl.dot(y2d, H, allow_tf32=False)

        # Reshape [16, 16] -> [16, 8, 2] -> even/odd nibbles
        y_q = tl.extra.cuda.libdevice.rint(y2d * inv_scale)
        y_q = tl.minimum(tl.maximum(y_q, -8.0), 7.0).to(tl.int32)
        y_even_odd = tl.reshape(y_q, (128, 2))
        lo, hi = tl.split(y_even_odd)
        packed = ((lo & 0x0F) | ((hi & 0x0F) << 4)).to(tl.uint8)
        tl.store(out_s4_ptr + row * stride_om + b * 128 + offs_pair, packed)


def quantize_convrot_256_s4(
    x: torch.Tensor,
    h16: torch.Tensor,
    rms_clip: float = 3.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ConvRot-256 + RMS-clipped per-token signed INT4 pack -> (x_s4 [M, K//2] uint8, x_scale [M] fp32)."""
    assert x.ndim == 2 and x.shape[1] % 256 == 0
    M, K = x.shape
    x_c = x.contiguous()
    out_s4 = torch.empty((M, K // 2), dtype=torch.uint8, device=x.device)
    out_scale = torch.empty((M,), dtype=torch.float32, device=x.device)
    _convrot256_quant_s4_kernel[(M,)](
        x_c, h16, out_s4, out_scale,
        M, K=K, N_BLOCKS=K // 256, RMS_CLIP=rms_clip,
        stride_xm=x_c.stride(0), stride_om=out_s4.stride(0),
        num_warps=4,
    )
    return out_s4, out_scale
