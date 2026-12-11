"""
Native sm_86 INT8 ConvRot Linear Kernel (int8_tensorwise + Regular Hadamard-256).

Matches ComfyUI / comfy-kitchen `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`:
  - Offline weights W_q [N, K] (int8, row-major) were rotated along K in groups of 256 by
    H_256 = (1/16) * kron(H_4, H_4, H_4, H_4), where:
        H_4 = [[ 1,  1,  1, -1],
               [ 1,  1, -1,  1],
               [ 1, -1,  1,  1],
               [-1,  1,  1,  1]]
  - Runtime forward:
      1. Rotate X [M, K] by H_256 per 256-wide group + dynamic per-row symmetric INT8 quantize
         -> X_q [M, K] (int8), x_scale [M] (fp32)
      2. TN INT8 Tensor Core GEMM: C_i32 = torch._int_mm(X_q, W_q.t())
      3. Fused Triton dequant epilogue: Y [M, N] (bf16/fp16) = C_i32 * x_scale[:, None] * w_scale[None, :]
         (avoids allocating 200+ MiB FP32 intermediate tensors).
"""

import time
import torch
import triton
import triton.language as tl


def build_regular_hadamard(size: int = 256, device="cuda", dtype=torch.float32) -> torch.Tensor:
    """Build normalized regular Hadamard matrix H_size = (1/sqrt(size)) * H_4^{⊗k}."""
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    assert cur == size, f"size must be a power of 4, got {size}"
    h = h * (size ** -0.5)
    return h.to(dtype).contiguous()


@triton.jit
def _radix4_stage_256(x):
    """Apply H_4 along the last axis of a (64, 4) reshaped view -> returns (64, 4)."""
    # x has shape [64, 4]; s = sum over axis 1 -> [64, 1]
    s = tl.sum(x, axis=1)[:, None]
    # H_4 * [a, b, c, d] = [s - 2d, s - 2c, s - 2b, s - 2a] (reversed order!)
    # Flip along axis 1 using matmul or explicit permutation is tricky in Triton 3.x without flip,
    # so we instead use Tensor Core tl.dot with H_16 (16x16) twice!
    return s - 2.0 * x


@triton.jit
def _convrot256_amax_kernel(
    x_ptr,
    h16_ptr,
    rot_ptr,
    row_scale_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_rm,
    stride_rk,
    NUM_GROUPS: tl.constexpr,
):
    """
    Fused Regular Hadamard-256 rotation + per-row amax.
    Since H_256 = H_16 ⊗ H_16 (with H_16 = (1/4) * H_4 ⊗ H_4, symmetric),
    for any 256-vector reshaped as A [16, 16]:
        vec(H_16 @ A @ H_16) == H_256 @ vec(A) !
    Both 16x16 matmuls execute directly on Tensor Cores in registers/SRAM!
    One program processes 1 row across all K/256 groups and writes rotated BF16 + fp32 row scale.
    """
    row = tl.program_id(0)
    if row >= M:
        return

    offs_16 = tl.arange(0, 16)
    h16 = tl.load(h16_ptr + offs_16[:, None] * 16 + offs_16[None, :])  # [16, 16] fp16/bf16

    amax = 0.0
    row_x_base = x_ptr + row * stride_xm
    row_r_base = rot_ptr + row * stride_rm

    for g in range(NUM_GROUPS):
        k_base = g * 256
        idx = k_base + offs_16[:, None] * 16 + offs_16[None, :]
        tile = tl.load(row_x_base + idx * stride_xk)  # [16, 16]
        # H_16 @ tile @ H_16 (both H_16 are symmetric)
        tmp = tl.dot(h16, tile, out_dtype=tl.float32).to(tile.dtype)
        rot = tl.dot(tmp, h16, out_dtype=tl.float32)
        g_max = tl.max(tl.abs(rot))
        amax = tl.maximum(amax, g_max)
        tl.store(row_r_base + idx * stride_rk, rot.to(tile.dtype))

    scale = tl.maximum(amax / 127.0, 1e-12)
    tl.store(row_scale_ptr + row, scale)




@triton.jit
def _swiglu_convrot256_amax_kernel(
    g_ptr,
    p_ptr,
    h16_ptr,
    rot_ptr,
    row_scale_ptr,
    M,
    K,
    stride_gm,
    stride_gk,
    stride_pm,
    stride_pk,
    stride_rm,
    stride_rk,
    NUM_GROUPS: tl.constexpr,
):
    """Fused SwiGLU (silu(g) * p) + Regular Hadamard-256 rotation + per-row amax.

    Eliminates materializing the intermediate [M, 12288] BF16 MLP activation tensor
    in global VRAM before the MLP down-projection.
    """
    row = tl.program_id(0)
    if row >= M:
        return

    offs_16 = tl.arange(0, 16)
    h16 = tl.load(h16_ptr + offs_16[:, None] * 16 + offs_16[None, :])

    amax = 0.0
    g_base = g_ptr + row * stride_gm
    p_base = p_ptr + row * stride_pm
    r_base = rot_ptr + row * stride_rm

    for g in range(NUM_GROUPS):
        k_base = g * 256
        idx = k_base + offs_16[:, None] * 16 + offs_16[None, :]
        gv = tl.load(g_base + idx * stride_gk).to(tl.float32)
        pv = tl.load(p_base + idx * stride_pk).to(tl.float32)
        tile = (gv * tl.sigmoid(gv) * pv).to(h16.dtype)
        tmp = tl.dot(h16, tile, out_dtype=tl.float32).to(h16.dtype)
        rot = tl.dot(tmp, h16, out_dtype=tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(rot)))
        tl.store(r_base + idx * stride_rk, rot.to(rot_ptr.dtype.element_ty))

    tl.store(row_scale_ptr + row, tl.maximum(amax / 127.0, 1e-8))


@triton.jit
def _quantize_rows_i8_kernel(
    rot_ptr,
    row_scale_ptr,
    out_ptr,
    M,
    K,
    stride_rm,
    stride_rk,
    stride_om,
    stride_ok,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    k_blk = tl.program_id(1)
    if row >= M:
        return
    offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs_k < K
    scale = tl.load(row_scale_ptr + row)
    inv_scale = 1.0 / scale
    val = tl.load(rot_ptr + row * stride_rm + offs_k * stride_rk, mask=mask, other=0.0).to(tl.float32)
    q = tl.extra.cuda.libdevice.rint(val * inv_scale)
    q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
    tl.store(out_ptr + row * stride_om + offs_k * stride_ok, q, mask=mask)


@triton.jit
def _dequant_i32_epilogue_kernel(
    c_ptr,
    xs_ptr,
    ws_ptr,
    y_ptr,
    M,
    N,
    stride_cm,
    stride_cn,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    c = tl.load(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, mask=mask, other=0).to(tl.float32)
    xs = tl.load(xs_ptr + offs_m, mask=offs_m < M, other=0.0)
    ws = tl.load(ws_ptr + offs_n, mask=offs_n < N, other=0.0)
    y = c * xs[:, None] * ws[None, :]
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, y.to(y_ptr.dtype.element_ty), mask=mask)




@triton.jit
def _fused_int8_gemm_bf16_kernel(
    a_ptr,
    b_ptr,
    xs_ptr,
    ws_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Fused sm_80/sm_86 INT8 Tensor-Core GEMM + FP32 scale -> BF16 epilogue.

    Eliminates writing/reading the full [M, N] INT32 accumulator matrix in global VRAM.
    Optimal for N >= K (e.g., Q/K/V/Out [M,4096]x[4096,4096] and MLP gate/proj [M,4096]x[12288,4096]).
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    xs = tl.load(xs_ptr + rm, mask=rm < M, other=0.0)
    ws = tl.load(ws_ptr + rn, mask=rn < N, other=0.0)
    out = (acc.to(tl.float32) * xs[:, None] * ws[None, :]).to(tl.bfloat16)
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, out, mask=mask)


def fused_int8_gemm_bf16(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w_i8: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Run fused INT8 Tensor-Core GEMM + BF16 dequant epilogue with zero INT32 buffer."""
    M, K = xq.shape
    N = w_i8.shape[0]
    y = torch.empty((M, N), device=xq.device, dtype=torch.bfloat16) if out is None else out.view(M, N)
    BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M = 128, 128, 128, 8
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _fused_int8_gemm_bf16_kernel[grid](
        xq, w_i8, xs, ws, y,
        M, N, K,
        xq.stride(0), xq.stride(1),
        w_i8.stride(0), w_i8.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_warps=8,
        num_stages=3,
    )
    return y


class ConvRotInt8Engine:
    """Reusable scratch-arena ConvRot INT8 W8A8 Linear engine for sm_86."""

    def __init__(self, device="cuda", dtype=torch.bfloat16):
        self.device = torch.device(device)
        self.dtype = dtype
        self.h16 = build_regular_hadamard(16, device=self.device, dtype=dtype)
        self._rot_buf = None
        self._xq_buf = None
        self._xs_buf = None

    def _ensure_scratch(self, M: int, K: int):
        if self._rot_buf is None or self._rot_buf.numel() < M * K:
            self._rot_buf = torch.empty((M, K), device=self.device, dtype=self.dtype)
            self._xq_buf = torch.empty((M, K), device=self.device, dtype=torch.int8)
        if self._xs_buf is None or self._xs_buf.numel() < M:
            self._xs_buf = torch.empty((M,), device=self.device, dtype=torch.float32)
        return (
            self._rot_buf.view(-1)[: M * K].view(M, K),
            self._xq_buf.view(-1)[: M * K].view(M, K),
            self._xs_buf[:M],
        )

    def quantize_convrot_256(self, x: torch.Tensor):
        """Rotate x [M, K] by H_256 and dynamically row-quantize to INT8."""
        assert x.ndim == 2 and x.shape[1] % 256 == 0
        M, K = x.shape
        x_c = x.contiguous()
        rot, xq, xs = self._ensure_scratch(M, K)
        num_groups = K // 256
        _convrot256_amax_kernel[(M,)](
            x_c, self.h16, rot, xs,
            M, K,
            x_c.stride(0), x_c.stride(1),
            rot.stride(0), rot.stride(1),
            NUM_GROUPS=num_groups,
            num_warps=4,
        )
        BLOCK_K = 1024
        _quantize_rows_i8_kernel[(M, triton.cdiv(K, BLOCK_K))](
            rot, xs, xq,
            M, K,
            rot.stride(0), rot.stride(1),
            xq.stride(0), xq.stride(1),
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return xq, xs


    def quantize_swiglu_convrot_256(
        self, g: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused SwiGLU(g, p) -> ConvRot-256 -> dynamic per-row INT8 quantization."""
        M, K = g.shape
        assert p.shape == (M, K) and K % 256 == 0
        g2 = g.contiguous()
        p2 = p.contiguous()
        rot, xq, xs = self._ensure_scratch(M, K)
        _swiglu_convrot256_amax_kernel[(M,)](
            g2, p2, self.h16, rot, xs,
            M, K,
            g2.stride(0), g2.stride(1),
            p2.stride(0), p2.stride(1),
            rot.stride(0), rot.stride(1),
            NUM_GROUPS=K // 256,
            num_warps=4,
        )
        BLOCK_K = 1024
        _quantize_rows_i8_kernel[(M, triton.cdiv(K, BLOCK_K))](
            rot, xs, xq,
            M, K,
            rot.stride(0), rot.stride(1),
            xq.stride(0), xq.stride(1),
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return xq, xs

    def linear(self, x: torch.Tensor, w_i8: torch.Tensor, w_scale: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        """
        Compute Y = X @ W^T where w_i8 [N, K] is offline ConvRot-256 INT8 quantized
        with per-output-channel fp32 scale w_scale [N] or [N, 1].
        """
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M, K = x2d.shape
        N = w_i8.shape[0]

        if M <= 16 or (M % 8 != 0):
            M_pad = max(32, ((M + 15) // 16) * 16)
            x_pad = torch.nn.functional.pad(x2d, (0, 0, 0, M_pad - M))
            xq, xs_pad = self.quantize_convrot_256(x_pad)
            c_i32 = torch._int_mm(xq, w_i8.t())[:M]
            xs = xs_pad[:M]
        else:
            xq, xs = self.quantize_convrot_256(x2d)
            c_i32 = torch._int_mm(xq, w_i8.t())

        ws = w_scale.reshape(-1)
        if out is None:
            y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        else:
            y = out.view(M, N)

        BLOCK_M, BLOCK_N = 32, 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _dequant_i32_epilogue_kernel[grid](
            c_i32, xs, ws, y,
            M, N,
            c_i32.stride(0), c_i32.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return y.view(*orig_shape[:-1], N)


def quantize_weight_convrot_reference(w_fp: torch.Tensor, group_size: int = 256):
    """Reference offline ConvRot-256 weight quantization (matches comfy-kitchen)."""
    N, K = w_fp.shape
    h = build_regular_hadamard(group_size, device=w_fp.device, dtype=torch.float32)
    w_rot = (w_fp.float().view(N, K // group_size, group_size) @ h).view(N, K)
    w_scale = (w_rot.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    w_i8 = torch.round(w_rot / w_scale).clamp(-127, 127).to(torch.int8)
    return w_i8.contiguous(), w_scale.contiguous()


def _self_test_and_bench():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Verify mathematical identity: vec(H_16 @ A @ H_16) == H_256 @ vec(A)
    h16 = build_regular_hadamard(16, device=dev, dtype=torch.float32)
    h256 = build_regular_hadamard(256, device=dev, dtype=torch.float32)
    v = torch.randn(8, 256, device=dev, dtype=torch.float32)
    ref_rot = v @ h256
    fast_rot = (h16 @ v.view(8, 16, 16) @ h16).view(8, 256)
    id_err = (ref_rot - fast_rot).abs().max().item()
    print(f"H_16⊗H_16 == H_256 max abs err: {id_err:.2e}")
    assert id_err < 1e-5

    # 2. Verify ConvRot INT8 linear accuracy vs FP32 exact matmul
    M, K, N = 4096, 4096, 12288
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * (K ** -0.5)
    # Inject synthetic channel outliers (the whole reason ConvRot exists!)
    x[:, ::64] *= 15.0

    w_i8, w_scale = quantize_weight_convrot_reference(w, group_size=256)
    engine = ConvRotInt8Engine(device=dev, dtype=torch.bfloat16)

    y_fp32 = x.float() @ w.float().t()
    y_convrot = engine.linear(x, w_i8, w_scale).float()
    cos_sim = torch.nn.functional.cosine_similarity(y_fp32.flatten(), y_convrot.flatten(), dim=0).item()
    rel_l2 = (y_fp32 - y_convrot).norm().item() / y_fp32.norm().item()
    print(f"Accuracy (M={M}, K={K}, N={N} with 15x outliers) | CosSim: {cos_sim:.6f} | Rel L2: {rel_l2:.4%}")

    # 3. Benchmark vs BF16 cuBLAS and raw _int_mm
    def bench(fn, iters=20, warmup=5):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters

    flops = 2 * M * K * N
    dt_bf16 = bench(lambda: torch.mm(x, w.t()))
    dt_convrot = bench(lambda: engine.linear(x, w_i8, w_scale))
    xq, xs = engine.quantize_convrot_256(x)
    dt_mm_only = bench(lambda: torch._int_mm(xq, w_i8.t()))
    dt_quant = bench(lambda: engine.quantize_convrot_256(x))

    print(f"\n--- Benchmark (M={M}, K={K}, N={N}) ---")
    print(f"BF16 cuBLAS mm           : {dt_bf16*1000:6.2f} ms | {(flops/1e12)/dt_bf16:5.1f} TFLOPS")
    print(f"INT8 _int_mm only (TN)   : {dt_mm_only*1000:6.2f} ms | {(flops/1e12)/dt_mm_only:5.1f} TOPS")
    print(f"ConvRot-256 + quant only : {dt_quant*1000:6.2f} ms")
    print(f"End-to-end ConvRot Linear: {dt_convrot*1000:6.2f} ms | {(flops/1e12)/dt_convrot:5.1f} eff. TOPS | Speedup vs BF16: {dt_bf16/dt_convrot:.2f}x")


if __name__ == "__main__":
    _self_test_and_bench()
