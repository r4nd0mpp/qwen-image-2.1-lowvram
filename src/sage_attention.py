"""
SageAttention-style INT8-QK / BF16-PV FlashAttention for sm_80/sm_86 (Triton 3.9).

Uses:
  - Per-token INT8 quantization for Q (zero overhead inside inner loop).
  - Channel-mean K-smoothing (K_smooth = K - mean_s(K), softmax-invariant) +
    per-64-token-block INT8 quantization for K.
  - Native sm_80/sm_86 INT8 Tensor Core Q @ K^T (`tl.dot(int8, int8, out_dtype=int32)`)
    at 2x BF16 throughput, with online FP32 softmax and BF16 P @ V accumulation.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_per_token_i8_kernel(
    x_ptr,          # [BH, S, D] bf16 (arbitrary strides)
    out_ptr,        # [BH, S, D] int8 (contiguous)
    scale_ptr,      # [BH, S] fp32 (contiguous)
    S,
    stride_xbh, stride_xs, stride_xd,
    stride_obh, stride_os, stride_od,
    stride_sbh, stride_ss,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)
    mask = offs_s[:, None] < S

    x = tl.load(
        x_ptr + pid_bh * stride_xbh + offs_s[:, None] * stride_xs + offs_d[None, :] * stride_xd,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(x / scale[:, None])
    q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)

    tl.store(
        out_ptr + pid_bh * stride_obh + offs_s[:, None] * stride_os + offs_d[None, :] * stride_od,
        q,
        mask=mask,
    )
    tl.store(scale_ptr + pid_bh * stride_sbh + offs_s * stride_ss, scale, mask=offs_s < S)


@triton.jit
def _quant_k_smooth_block_i8_kernel(
    k_ptr,          # [BH, S, D] bf16 (arbitrary strides)
    mean_ptr,       # [BH, D] fp32 (contiguous)
    out_ptr,        # [BH, S, D] int8 (contiguous)
    scale_ptr,      # [BH, NUM_BLK] fp32 (contiguous)
    S,
    stride_kbh, stride_ks, stride_kd,
    stride_obh, stride_os, stride_od,
    stride_sbh, stride_sb,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)
    mask = offs_s[:, None] < S

    k = tl.load(
        k_ptr + pid_bh * stride_kbh + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    m = tl.load(mean_ptr + pid_bh * D + offs_d)
    k = tl.where(mask, k - m[None, :], 0.0)

    amax = tl.max(tl.abs(k))
    scale = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(k / scale)
    q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)

    tl.store(
        out_ptr + pid_bh * stride_obh + offs_s[:, None] * stride_os + offs_d[None, :] * stride_od,
        q,
        mask=mask,
    )
    tl.store(scale_ptr + pid_bh * stride_sbh + pid_s * stride_sb, scale)


@triton.jit
def _sage_int8_qk_fwd_kernel(
    q_ptr, k_ptr, v_ptr,
    qs_ptr, ks_ptr,
    out_ptr,
    S_q, S_k,
    sm_scale_log2,
    stride_qbh, stride_qs, stride_qd,
    stride_kbh, stride_ks, stride_kd,
    stride_vbh, stride_vs, stride_vd,
    stride_obh, stride_os, stride_od,
    stride_qs_bh, stride_ks_bh,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S_q

    q = tl.load(
        q_ptr + pid_bh * stride_qbh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0,
    )
    q_scale = tl.load(qs_ptr + pid_bh * stride_qs_bh + offs_m, mask=mask_m, other=0.0)
    q_scale_sm = q_scale * sm_scale_log2

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    k_base = k_ptr + pid_bh * stride_kbh
    v_base = v_ptr + pid_bh * stride_vbh
    ks_base = ks_ptr + pid_bh * stride_ks_bh

    num_n = tl.cdiv(S_k, BLOCK_N)
    for n_idx in range(0, num_n):
        start_n = n_idx * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S_k

        k_t = tl.load(
            k_base + offs_n[None, :] * stride_ks + offs_d[:, None] * stride_kd,
            mask=mask_n[None, :],
            other=0,
        )
        qk_i32 = tl.dot(q, k_t, out_dtype=tl.int32)
        k_scale = tl.load(ks_base + n_idx)
        qk = qk_i32.to(tl.float32) * (q_scale_sm[:, None] * k_scale)
        qk = tl.where(mask_n[None, :], qk, -1.0e9)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(tl.bfloat16), v, acc, out_dtype=tl.float32)
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(
        out_ptr + pid_bh * stride_obh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None],
    )


def sage_attention_int8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bidirectional INT8-QK / BF16-PV FlashAttention for [B, H, S, D] BF16 tensors (B == 1)."""
    B, H, S_q, D = q.shape
    S_k = k.shape[2]
    assert B == 1 and D in (64, 128), f"Unsupported shape: {q.shape}"
    q3 = q[0]  # [H, S_q, D] (preserves non-contiguous strides without copy!)
    k3 = k[0]  # [H, S_k, D]
    v3 = v[0]  # [H, S_k, D]

    BLOCK_M, BLOCK_N = 128, 64
    num_kb = triton.cdiv(S_k, BLOCK_N)

    q_i8 = torch.empty((H, S_q, D), device=q.device, dtype=torch.int8)
    k_i8 = torch.empty((H, S_k, D), device=k.device, dtype=torch.int8)
    qs = torch.empty((H, S_q), device=q.device, dtype=torch.float32)
    ks = torch.empty((H, num_kb), device=k.device, dtype=torch.float32)

    km = k3.float().mean(dim=1).contiguous()
    _quant_per_token_i8_kernel[(triton.cdiv(S_q, 32), H)](
        q3, q_i8, qs, S_q,
        q3.stride(0), q3.stride(1), q3.stride(2),
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
        qs.stride(0), qs.stride(1),
        D=D, BLOCK_S=32, num_warps=4,
    )
    _quant_k_smooth_block_i8_kernel[(num_kb, H)](
        k3, km, k_i8, ks, S_k,
        k3.stride(0), k3.stride(1), k3.stride(2),
        k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
        ks.stride(0), ks.stride(1),
        D=D, BLOCK_S=BLOCK_N, num_warps=4,
    )

    out = torch.empty((H, S_q, D), device=q.device, dtype=torch.bfloat16)
    sm_scale_log2 = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _sage_int8_qk_fwd_kernel[(triton.cdiv(S_q, BLOCK_M), H)](
        q_i8, k_i8, v3, qs, ks, out,
        S_q, S_k, sm_scale_log2,
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
        k_i8.stride(0), k_i8.stride(1), k_i8.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        qs.stride(0), ks.stride(0),
        D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=2,
    )
    return out.unsqueeze(0)
