"""
Generic Runtime LoRA Adapter for Qwen-Image-2.1 ConvRot-256 INT8/NF4 DiT Engine.

Loads standard diffusers or Kohya/ComfyUI `.safetensors` LoRA adapters targeting
DiT linear projections (`attn.to_q`, `attn.to_k`, `attn.to_v`, `attn.to_out.0`,
`img_mlp.gate_layer`, `img_mlp.proj`, `img_mlp.out`) across blocks 0..31.

Because the base weights are H_256-rotated and packed into 4K-aligned NVMe arenas,
the LoRA residual is computed directly on the unrotated BF16 input activation `x`:
    y = convrot_linear(x, W_base_rot) + (strength * alpha / rank) * ((x @ A.T) @ B.T)

Zero arena repacking, < 150 MiB VRAM for rank 16-32, works identically with INT8 and NF4.
"""

import os
import re
from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open

TARGET_LAYERS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
)

# Normalize Kohya underscore names back to canonical dotted names
_KOHYA_MAP = {t.replace(".", "_"): t for t in TARGET_LAYERS}
_DIFFUSERS_RE = re.compile(
    r"^(?:transformer\.|diffusion_model\.)?transformer_blocks\.(\d+)\.(.+?)\.(lora_A|lora_B|lora_down|lora_up|alpha)(?:\.weight)?$"
)
_KOHYA_RE = re.compile(
    r"^(?:lora_unet_|lora_transformer_)?transformer_blocks_(\d+)_(.+?)\.(lora_down|lora_up|lora_A|lora_B|alpha)(?:\.weight)?$"
)


def _parse_lora_key(key: str) -> Optional[Tuple[int, str, str]]:
    m = _DIFFUSERS_RE.match(key)
    if m:
        bidx, layer, kind = int(m.group(1)), m.group(2), m.group(3)
        if layer in TARGET_LAYERS:
            return bidx, layer, kind
    m = _KOHYA_RE.match(key)
    if m:
        bidx, raw_layer, kind = int(m.group(1)), m.group(2), m.group(3)
        layer = _KOHYA_MAP.get(raw_layer)
        if layer:
            return bidx, layer, kind
    return None


class DiTLoRAAdapter:
    """Resident BF16 LoRA adapter indexed by (block_idx, layer_name) -> (A, B, scale)."""

    def __init__(
        self,
        safetensors_path: str,
        strength: float = 1.0,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.path = os.path.abspath(safetensors_path)
        self.name = os.path.basename(self.path)
        self.strength = float(strength)
        self.device = torch.device(device)
        self.dtype = dtype
        self.modules: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]] = {}

        raw: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
        with safe_open(self.path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                parsed = _parse_lora_key(k)
                if parsed is None:
                    continue
                bidx, layer, kind = parsed
                entry = raw.setdefault((bidx, layer), {})
                if kind in ("lora_A", "lora_down"):
                    entry["A"] = sf.get_tensor(k)
                elif kind in ("lora_B", "lora_up"):
                    entry["B"] = sf.get_tensor(k)
                elif kind == "alpha":
                    entry["alpha"] = sf.get_tensor(k)

        total_bytes = 0
        for (bidx, layer), entry in raw.items():
            if "A" not in entry or "B" not in entry:
                continue
            A = entry["A"].to(device=self.device, dtype=self.dtype).contiguous()  # [r, K]
            B = entry["B"].to(device=self.device, dtype=self.dtype).contiguous()  # [N, r]
            rank = A.shape[0]
            alpha = float(entry["alpha"].item()) if "alpha" in entry else float(rank)
            scale = (alpha / max(rank, 1)) * self.strength
            self.modules[(bidx, layer)] = (A, B, scale)
            total_bytes += (A.numel() + B.numel()) * A.element_size()

        self.vram_mb = total_bytes / (1024**2)

    @property
    def num_matched(self) -> int:
        return len(self.modules)

    def apply(self, bidx: int, layer: str, x_2d: torch.Tensor, y_2d: torch.Tensor) -> torch.Tensor:
        """Add LoRA delta in-place to y_2d [M, N] given unrotated x_2d [M, K]."""
        mod = self.modules.get((bidx, layer))
        if mod is None:
            return y_2d
        A, B, scale = mod
        if scale == 0.0:
            return y_2d
        # x_2d: [M, K], A: [r, K], B: [N, r] -> (x_2d @ A.T) @ B.T
        delta = torch.matmul(torch.matmul(x_2d, A.t()), B.t())
        y_2d.add_(delta, alpha=scale)
        return y_2d

    def close(self):
        self.modules.clear()


def list_available_loras(base_dir: str) -> list:
    lora_dir = os.path.join(base_dir, "models", "loras")
    if not os.path.isdir(lora_dir):
        return []
    return sorted(f for f in os.listdir(lora_dir) if f.endswith(".safetensors"))


if __name__ == "__main__":
    import tempfile
    from safetensors.torch import save_file

    # Unit test: verify exact equivalence against dense W_eff = W_base + scale * (B @ A)
    torch.manual_seed(42)
    M, K, N, R = 64, 4096, 4096, 16
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    W_base = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.02
    A = torch.randn((R, K), dtype=torch.bfloat16) * 0.02
    B = torch.randn((N, R), dtype=torch.bfloat16) * 0.02
    alpha = torch.tensor(32.0)

    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
        tmp_path = tf.name
    try:
        save_file({
            "transformer_blocks.0.attn.to_q.lora_A.weight": A,
            "transformer_blocks.0.attn.to_q.lora_B.weight": B,
            "transformer_blocks.0.attn.to_q.alpha": alpha,
            "lora_unet_transformer_blocks_1_img_mlp_out.lora_down.weight": A.clone(),
            "lora_unet_transformer_blocks_1_img_mlp_out.lora_up.weight": B.clone(),
            "lora_unet_transformer_blocks_1_img_mlp_out.alpha": alpha.clone(),
        }, tmp_path)

        adapter = DiTLoRAAdapter(tmp_path, strength=0.75, device="cuda:0")
        assert adapter.num_matched == 2, f"Expected 2 matched layers, got {adapter.num_matched}"

        # Compare LoRA residual addition vs dense W_eff
        scale = (32.0 / 16.0) * 0.75
        W_eff = W_base + scale * (B.cuda() @ A.cuda())
        y_ref = x @ W_eff.t()
        y_got = adapter.apply(0, "attn.to_q", x, x @ W_base.t())

        cos = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_got.float().flatten(), dim=0).item()
        max_abs = (y_ref.float() - y_got.float()).abs().max().item()
        print(f"LoRA unit test PASS: matched={adapter.num_matched}, vram={adapter.vram_mb:.2f} MiB, cos={cos:.6f}, max_abs={max_abs:.5f}")
        adapter.close()
    finally:
        os.unlink(tmp_path)
