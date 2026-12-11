import torch
from src.dit_engine import apply_rotary_emb_complex, rms_norm
from src.fused_ops import fused_rmsnorm_rope_bhsd


def test_fused_rmsnorm_rope_bhsd_matches_reference():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(0)
    S, H, D = 256, 32, 128
    x = torch.randn(1, S, H, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(S, D // 2, device="cuda", dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)

    ref = apply_rotary_emb_complex(
        rms_norm(x, w, eps=1e-6, zero_centered=False), freqs_cis
    ).transpose(1, 2).contiguous()

    got = fused_rmsnorm_rope_bhsd(
        x, w, freqs_cis.real.contiguous(), freqs_cis.imag.contiguous(), eps=1e-6
    )

    assert got.shape == ref.shape
    assert got.is_contiguous()
    cos = torch.nn.functional.cosine_similarity(
        ref.float().flatten(), got.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999, f"cos too low: {cos}"


def test_fused_swiglu_convrot_256_matches_reference():
    if not torch.cuda.is_available():
        return
    from src.convrot_int8 import ConvRotInt8Engine
    from src.fused_ops import fused_swiglu

    torch.manual_seed(1)
    S, K = 128, 12288
    g = torch.randn(S, K, device="cuda", dtype=torch.bfloat16)
    p = torch.randn(S, K, device="cuda", dtype=torch.bfloat16)
    eng = ConvRotInt8Engine(device="cuda:0", dtype=torch.bfloat16)

    xq_ref, xs_ref = eng.quantize_convrot_256(fused_swiglu(g, p, inplace_gate=False))
    xq_ref, xs_ref = xq_ref.clone(), xs_ref.clone()
    xq_got, xs_got = eng.quantize_swiglu_convrot_256(g, p)

    cos = torch.nn.functional.cosine_similarity(
        (xq_ref.float() * xs_ref[:, None]).flatten(),
        (xq_got.float() * xs_got[:, None]).flatten(),
        dim=0,
    ).item()
    assert cos > 0.999999, f"cos too low: {cos}"


def test_fused_int8_gemm_bf16_bit_exact():
    if not torch.cuda.is_available():
        return
    import triton
    from src.convrot_int8 import _dequant_i32_epilogue_kernel, fused_int8_gemm_bf16

    torch.manual_seed(2)
    M, N, K = 256, 512, 256
    xq = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    w = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    xs = torch.randn(M, device="cuda", dtype=torch.float32) * 0.01
    ws = torch.randn(N, device="cuda", dtype=torch.float32) * 0.01

    c_i32 = torch._int_mm(xq, w.t())
    ref = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    _dequant_i32_epilogue_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 128))](
        c_i32, xs, ws, ref, M, N, c_i32.stride(0), c_i32.stride(1), ref.stride(0), ref.stride(1),
        BLOCK_M=32, BLOCK_N=128, num_warps=4,
    )
    got = fused_int8_gemm_bf16(xq, xs, w, ws)
    assert (ref.float() - got.float()).abs().max().item() == 0.0


def test_sage_attention_int8_accuracy():
    if not torch.cuda.is_available():
        return
    import torch.nn.functional as F
    from src.sage_attention import sage_attention_int8

    torch.manual_seed(3)
    q = torch.randn(1, 32, 512, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 32, 576, 128, device="cuda", dtype=torch.bfloat16) + 0.5
    v = torch.randn(1, 32, 576, 128, device="cuda", dtype=torch.bfloat16)

    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    got = sage_attention_int8(q, k, v)
    cos = F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
    assert cos > 0.9995, f"SageAttention INT8 cos too low: {cos}"


def test_w4a4_gemm_and_convrot_s4():
    """Verify native sm_86 NVRTC W4A4 INT4 Tensor-Core GEMM & fused ConvRot-256 s4 quantization."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return
    from src.convrot_int8 import build_regular_hadamard
    from src.w4a4_kernel import w4a4_gemm_bf16, quantize_convrot_256_s4

    M, K, N = 256, 512, 256
    torch.manual_seed(7)
    h16 = build_regular_hadamard(16, device="cuda", dtype=torch.bfloat16)
    h256 = build_regular_hadamard(256, device="cuda", dtype=torch.float32)

    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    x_s4, xs = quantize_convrot_256_s4(x, h16, rms_clip=3.5)

    # Unpack s4 -> int8
    lo = (x_s4 & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = ((x_s4 >> 4) & 0x0F).to(torch.int8)
    hi = torch.where(hi >= 8, hi - 16, hi)
    x_unp = torch.stack([lo, hi], dim=-1).view(M, K).float() * xs.unsqueeze(1)

    x_rot_ref = (x.float().view(M, K // 256, 256) @ h256).view(M, K)
    rms = (x_rot_ref ** 2).mean(dim=1, keepdim=True).sqrt()
    s_ref = (rms * 3.5 / 7.0).clamp(min=1e-8)
    x_q_ref = (x_rot_ref / s_ref).round().clamp(-8, 7) * s_ref
    cos_q = torch.nn.functional.cosine_similarity(x_unp.flatten(), x_q_ref.flatten(), dim=0).item()
    assert cos_q > 0.9999, f"ConvRot-256 s4 quant mismatch: cos={cos_q}"

    w_i8 = torch.randint(-8, 8, (N, K), dtype=torch.int8, device="cuda")
    w_s4 = ((w_i8[:, 0::2] & 0x0F).to(torch.uint8) | ((w_i8[:, 1::2] & 0x0F).to(torch.uint8) << 4)).contiguous()
    ws = (torch.rand(N, device="cuda") * 0.05 + 0.005).float()

    y = w4a4_gemm_bf16(x_s4, w_s4, xs, ws)
    y_ref = (x_unp @ (w_i8.float() * ws.unsqueeze(1)).T).to(torch.bfloat16)
    cos_g = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.float().flatten(), dim=0).item()
    assert cos_g > 0.99995, f"W4A4 GEMM mismatch: cos={cos_g}"
