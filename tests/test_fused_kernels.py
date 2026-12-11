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
