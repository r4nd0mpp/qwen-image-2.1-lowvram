import os
import tempfile
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from src.lora_loader import DiTLoRAAdapter
from src.web_demo import app

client = TestClient(app)


def test_lora_loader_equivalence():
    torch.manual_seed(0)
    M, K, N, R = 16, 256, 256, 8
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    W_base = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.02
    A = torch.randn((R, K), dtype=torch.bfloat16) * 0.02
    B = torch.randn((N, R), dtype=torch.bfloat16) * 0.02
    alpha = torch.tensor(16.0)

    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
        p = tf.name
    try:
        save_file({
            "transformer_blocks.0.attn.to_q.lora_A.weight": A,
            "transformer_blocks.0.attn.to_q.lora_B.weight": B,
            "transformer_blocks.0.attn.to_q.alpha": alpha,
            "lora_unet_transformer_blocks_2_img_mlp_out.lora_down.weight": A.clone(),
            "lora_unet_transformer_blocks_2_img_mlp_out.lora_up.weight": B.clone(),
            "lora_unet_transformer_blocks_2_img_mlp_out.alpha": alpha.clone(),
        }, p)
        ad = DiTLoRAAdapter(p, strength=0.5, device=dev)
        assert ad.num_matched == 2
        scale = (16.0 / 8.0) * 0.5
        W_eff = W_base + scale * (B.to(dev) @ A.to(dev))
        y_ref = x @ W_eff.t()
        y_got = ad.apply(0, "attn.to_q", x, x @ W_base.t())
        cos = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_got.float().flatten(), dim=0).item()
        assert cos > 0.9999
        ad.close()
    finally:
        os.unlink(p)


def test_web_history_and_lora_guardrail():
    r = client.get("/")
    assert r.status_code == 200
    assert "Recent History" not in r.text
    assert client.get("/api/history?limit=5").status_code == 404

    r2 = client.post("/api/generate", json={"prompt": "test", "lora": "nonexistent.safetensors"})
    assert r2.status_code == 400
    assert "LoRA not found" in r2.json()["detail"]
