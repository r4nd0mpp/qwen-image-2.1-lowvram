"""
Fused Triton elementwise kernels for Qwen-Image-2.1-Turbo DiT on sm_86.
Minimizes VRAM bandwidth & intermediate allocations on 4 GB RTX 3050:
  - fused_adaln_modulate: LayerNorm(no_affine, eps=1e-6) * (1 + scale)
  - fused_tanh_residual:  x + tanh(gate) * y
  - fused_swiglu:         silu(gate) * proj
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_modulate_kernel(
    x_ptr,
    scale_real_ptr,
    scale_zero_ptr,
    mask_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    eps: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / D
    norm = diff * tl.rsqrt(var + eps)

    if USE_MASK:
        is_target = tl.load(mask_ptr + row) != 0
        s = tl.where(
            is_target,
            tl.load(scale_real_ptr + offs, mask=m, other=0.0).to(tl.float32),
            tl.load(scale_zero_ptr + offs, mask=m, other=0.0).to(tl.float32),
        )
    else:
        s = tl.load(scale_real_ptr + offs, mask=m, other=0.0).to(tl.float32)

    y = norm * (1.0 + s)
    tl.store(out_ptr + row * D + offs, y.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _tanh_residual_kernel(
    x_ptr,
    y_ptr,
    gate_real_ptr,
    gate_zero_ptr,
    mask_ptr,
    out_ptr,
    M,
    D: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    if row >= M:
        return
    offs = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    m = offs < D
    idx = row * D + offs
    x = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + idx, mask=m, other=0.0).to(tl.float32)
    if USE_MASK:
        is_target = tl.load(mask_ptr + row) != 0
        g = tl.where(
            is_target,
            tl.load(gate_real_ptr + offs, mask=m, other=0.0).to(tl.float32),
            tl.load(gate_zero_ptr + offs, mask=m, other=0.0).to(tl.float32),
        )
    else:
        g = tl.load(gate_real_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g_tanh = tl.extra.cuda.libdevice.tanh(g)
    out = x + g_tanh * y
    tl.store(out_ptr + idx, out.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_kernel(gate_ptr, proj_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    g = tl.load(gate_ptr + offs, mask=m, other=0.0).to(tl.float32)
    p = tl.load(proj_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * p
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=m)


def fused_adaln_modulate(
    x: torch.Tensor,
    scale_real: torch.Tensor,
    scale_zero: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x: [B=1, M, D], scale_real/zero: [D], target_mask: [M] bool or None."""
    assert x.shape[0] == 1
    M, D = x.shape[1], x.shape[2]
    x_c = x.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    use_mask = target_mask is not None and scale_zero is not None
    mask_u8 = target_mask.to(torch.uint8).contiguous() if use_mask else scale_real
    sz = scale_zero.contiguous() if use_mask else scale_real
    BLOCK_D = triton.next_power_of_2(D)
    _adaln_modulate_kernel[(M,)](
        x_c,
        scale_real.contiguous(),
        sz,
        mask_u8,
        out,
        M,
        D=D,
        eps=eps,
        USE_MASK=use_mask,
        BLOCK_D=BLOCK_D,
        num_warps=8 if BLOCK_D >= 4096 else 4,
    )
    return out


def fused_tanh_residual(
    x: torch.Tensor,
    y: torch.Tensor,
    gate_real: torch.Tensor,
    gate_zero: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
    inplace: bool = True,
) -> torch.Tensor:
    """Compute x + tanh(gate) * y (in-place on x when inplace=True)."""
    assert x.shape[0] == 1
    M, D = x.shape[1], x.shape[2]
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = x_c if inplace else torch.empty_like(x_c)
    use_mask = target_mask is not None and gate_zero is not None
    mask_u8 = target_mask.to(torch.uint8).contiguous() if use_mask else gate_real
    gz = gate_zero.contiguous() if use_mask else gate_real
    BLOCK_D = 1024
    _tanh_residual_kernel[(M, triton.cdiv(D, BLOCK_D))](
        x_c,
        y_c,
        gate_real.contiguous(),
        gz,
        mask_u8,
        out,
        M,
        D=D,
        USE_MASK=use_mask,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return out


def fused_swiglu(gate: torch.Tensor, proj: torch.Tensor, inplace_gate: bool = True) -> torch.Tensor:
    """Compute silu(gate) * proj."""
    g_c = gate.contiguous()
    p_c = proj.contiguous()
    out = g_c if inplace_gate else torch.empty_like(g_c)
    N = g_c.numel()
    BLOCK = 1024
    _swiglu_kernel[(triton.cdiv(N, BLOCK),)](g_c, p_c, out, N, BLOCK=BLOCK, num_warps=4)
    return out


@triton.jit
def _fused_rmsnorm_rope_bhsd_kernel(
    x_ptr,          # [S, H, D] bf16 (contiguous)
    w_ptr,          # [D] bf16/fp32
    cos_ptr,        # [S, D//2] fp32
    sin_ptr,        # [S, D//2] fp32
    out_ptr,        # [H, S, D] bf16 (contiguous)
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    eps: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_s >= S:
        return

    offs_half = tl.arange(0, HALF_D)
    base_in = (pid_s * H + pid_h) * D
    x_even = tl.load(x_ptr + base_in + offs_half * 2).to(tl.float32)
    x_odd = tl.load(x_ptr + base_in + offs_half * 2 + 1).to(tl.float32)

    mean_sq = tl.sum(x_even * x_even + x_odd * x_odd, axis=0) / D
    rrms = tl.rsqrt(mean_sq + eps)

    w_even = tl.load(w_ptr + offs_half * 2).to(tl.float32)
    w_odd = tl.load(w_ptr + offs_half * 2 + 1).to(tl.float32)

    re = x_even * rrms * w_even
    im = x_odd * rrms * w_odd

    c = tl.load(cos_ptr + pid_s * HALF_D + offs_half)
    s = tl.load(sin_ptr + pid_s * HALF_D + offs_half)

    out_re = (re * c - im * s).to(tl.bfloat16)
    out_im = (re * s + im * c).to(tl.bfloat16)

    base_out = (pid_h * S + pid_s) * D
    tl.store(out_ptr + base_out + offs_half * 2, out_re)
    tl.store(out_ptr + base_out + offs_half * 2 + 1, out_im)


def fused_rmsnorm_rope_bhsd(
    x: torch.Tensor,
    weight: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused RMSNorm + complex 3D RoPE + BHSD transpose.

    Reads contiguous [1, S, H, D] (or [S, H, D]) BF16 and writes contiguous
    [1, H, S, D] BF16 directly for FlashAttention-2 SDPA without intermediate
    FP32 buffers or transpose copies.
    """
    if x.ndim == 4:
        b, s, h, d = x.shape
        assert b == 1
        x3 = x.contiguous().view(s, h, d)
    else:
        s, h, d = x.shape
        x3 = x.contiguous()
    out = torch.empty((1, h, s, d), device=x.device, dtype=x.dtype)
    _fused_rmsnorm_rope_bhsd_kernel[(s, h)](
        x3,
        weight.contiguous(),
        freqs_cos.contiguous(),
        freqs_sin.contiguous(),
        out,
        s,
        H=h,
        D=d,
        HALF_D=d // 2,
        eps=eps,
        num_warps=2,
    )
    return out
