"""
Phase 3D: Standalone Low-VRAM Tiled RGBA VAE Decoder for Qwen-Image-2.1.

Loads `vae/qwen_image_2.1_vae_bf16.safetensors` (ComfyUI/Wan key layout, 0.68 GB) and
`vae/config.json` (`latents_mean`, `latents_std`) directly with zero diffusers dependency.
Supports full 64-channel -> 16x spatial RGBA decoding with overlapping tiled decode
to stay well inside the 4 GB VRAM envelope.
"""

import json
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open


class RMSNormChannel(nn.Module):
    def __init__(self, dim: int, shape: Tuple[int, ...]):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        norm = F.normalize(x.float(), dim=1).to(dt)
        return norm * self.scale * self.gamma


class Conv2dFrom5D(nn.Module):
    """Single-frame specialization of QwenImage21CausalConv3d (kernel_t=1)."""

    def __init__(self, in_c: int, out_c: int, k: int, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 1, H, W] -> squeeze T=1 -> Conv2d -> unsqueeze
        return self.conv(x.squeeze(2)).unsqueeze(2)


class DupUpShortcut(nn.Module):
    """Single-frame (first_chunk=True) QwenImage21DupUp3D residual upsample shortcut."""

    def __init__(self, in_c: int, out_c: int, factor_t: int, factor_s: int = 2):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert (out_c * self.factor) % in_c == 0
        self.repeats = (out_c * self.factor) // in_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Matches QwenImage21DupUp3D.forward(x, first_chunk=True) exactly for T=1
        b, _, t, h, w = x.shape
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(b, self.out_c, self.factor_t, self.factor_s, self.factor_s, t, h, w)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(b, self.out_c, t * self.factor_t, h * self.factor_s, w * self.factor_s)
        return x[:, :, self.factor_t - 1 :, :, :]


class ResidualBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.norm1 = RMSNormChannel(in_c, (in_c, 1, 1, 1))
        self.conv1 = Conv2dFrom5D(in_c, out_c, 3, padding=1)
        self.norm2 = RMSNormChannel(out_c, (out_c, 1, 1, 1))
        self.conv2 = Conv2dFrom5D(out_c, out_c, 3, padding=1)
        self.shortcut = Conv2dFrom5D(in_c, out_c, 1, padding=0) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shortcut(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNormChannel(dim, (dim, 1, 1))
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2d = self.norm(x2d)
        qkv = self.to_qkv(x2d).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        out = self.proj(out).view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return out + identity


class SpatialUpsampler(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2d = F.interpolate(x2d.float(), scale_factor=(2.0, 2.0), mode="nearest-exact").to(x.dtype)
        x2d = self.conv(x2d)
        return x2d.view(b, t, c, h * 2, w * 2).permute(0, 2, 1, 3, 4)


class ResidualUpBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, num_res: int = 3, up_flag: bool = True, temporal_up: bool = False):
        super().__init__()
        self.resnets = nn.ModuleList()
        cur = in_c
        for _ in range(num_res):
            self.resnets.append(ResidualBlock(cur, out_c))
            cur = out_c
        self.upsampler = SpatialUpsampler(out_c) if up_flag else None
        self.avg_shortcut = DupUpShortcut(in_c, out_c, factor_t=2 if temporal_up else 1, factor_s=2) if up_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_copy = x
        for r in self.resnets:
            x = r(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy)
        return x


class QwenImage21VAEDecoder(nn.Module):
    def __init__(self, config_path: str):
        super().__init__()
        with open(config_path) as f:
            cfg = json.load(f)

        self.z_dim = cfg.get("z_dim", 64)
        self.spatial_compression = cfg.get("scale_factor_spatial", 16)
        base_dim = cfg.get("decoder_base_dim", 144)
        dim_mult = cfg.get("dim_mult", [1, 2, 4, 8, 8])
        temp_up = cfg.get("temperal_downsample", [False, True, True, True])[::-1]
        out_channels = cfg.get("out_channels", 4)
        num_res_blocks = cfg.get("num_res_blocks", 2)

        self.register_buffer("latents_mean", torch.tensor(cfg["latents_mean"], dtype=torch.float32).view(1, self.z_dim, 1, 1, 1))
        self.register_buffer("latents_std", torch.tensor(cfg["latents_std"], dtype=torch.float32).view(1, self.z_dim, 1, 1, 1))

        dims = [base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv2 = Conv2dFrom5D(self.z_dim, self.z_dim, 1, padding=0)
        self.conv_in = Conv2dFrom5D(self.z_dim, dims[0], 3, padding=1)
        self.mid_res0 = ResidualBlock(dims[0], dims[0])
        self.mid_attn = AttentionBlock(dims[0])
        self.mid_res1 = ResidualBlock(dims[0], dims[0])

        self.up_blocks = nn.ModuleList()
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            up_flag = i != len(dim_mult) - 1
            self.up_blocks.append(
                ResidualUpBlock(
                    in_d, out_d, num_res=num_res_blocks + 1, up_flag=up_flag, temporal_up=temp_up[i] if up_flag else False
                )
            )
        self.norm_out = RMSNormChannel(dims[-1], (dims[-1], 1, 1, 1))
        self.conv_out = Conv2dFrom5D(dims[-1], out_channels, 3, padding=1)

    def load_safetensors(self, path: str):
        sd = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not (k.startswith("conv2.") or k.startswith("decoder.")):
                    continue
                if "time_conv" in k:
                    continue  # unused for T=1 single-image decode
                t = f.get_tensor(k)
                if t.ndim == 5 and t.shape[2] == 1:
                    t = t.squeeze(2)

                # Map ComfyUI/Wan keys to our clean module names
                if k.startswith("conv2."):
                    nk = "conv2.conv." + k.split(".", 1)[1]
                elif k.startswith("decoder.conv1."):
                    nk = "conv_in.conv." + k.split(".", 2)[2]
                elif k.startswith("decoder.head.0."):
                    nk = "norm_out." + k.split(".", 3)[3]
                elif k.startswith("decoder.head.2."):
                    nk = "conv_out.conv." + k.split(".", 3)[3]
                elif k.startswith("decoder.middle."):
                    parts = k.split(".")
                    idx = parts[2]
                    if idx == "0":
                        nk = self._map_res("mid_res0", parts[3:])
                    elif idx == "1":
                        nk = "mid_attn." + ".".join(parts[3:])
                    elif idx == "2":
                        nk = self._map_res("mid_res1", parts[3:])
                    else:
                        raise KeyError(k)
                elif k.startswith("decoder.upsamples."):
                    parts = k.split(".")
                    blk = int(parts[2])
                    sub = int(parts[4])
                    if sub < 3:
                        nk = self._map_res(f"up_blocks.{blk}.resnets.{sub}", parts[5:])
                    elif sub == 3 and parts[5] == "resample" and parts[6] == "1":
                        nk = f"up_blocks.{blk}.upsampler.conv." + parts[7]
                    else:
                        raise KeyError(k)
                else:
                    raise KeyError(k)
                sd[nk] = t

        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if m not in ("latents_mean", "latents_std")]
        assert not missing and not unexpected, f"VAE load mismatch! missing={missing}, unexpected={unexpected}"

    @staticmethod
    def _map_res(prefix: str, tail: list) -> str:
        if tail[0] == "shortcut":
            return f"{prefix}.shortcut.conv.{tail[1]}"
        assert tail[0] == "residual"
        idx, param = tail[1], tail[2]
        if idx == "0":
            return f"{prefix}.norm1.{param}"
        if idx == "2":
            return f"{prefix}.conv1.conv.{param}"
        if idx == "3":
            return f"{prefix}.norm2.{param}"
        if idx == "6":
            return f"{prefix}.conv2.conv.{param}"
        raise KeyError(f"{prefix} {tail}")

    def _decode_raw(self, z: torch.Tensor) -> torch.Tensor:
        x = self.conv2(z)
        x = self.conv_in(x)
        x = self.mid_res0(x)
        x = self.mid_attn(x)
        x = self.mid_res1(x)
        for up in self.up_blocks:
            x = up(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return x

    @staticmethod
    def _blend_v(a: torch.Tensor, b: torch.Tensor, blend: int) -> torch.Tensor:
        blend = min(a.shape[-2], b.shape[-2], blend)
        w = torch.linspace(0.0, 1.0, blend, device=b.device, dtype=b.dtype).view(1, 1, 1, blend, 1)
        b[:, :, :, :blend, :] = a[:, :, :, -blend:, :] * (1.0 - w) + b[:, :, :, :blend, :] * w
        return b

    @staticmethod
    def _blend_h(a: torch.Tensor, b: torch.Tensor, blend: int) -> torch.Tensor:
        blend = min(a.shape[-1], b.shape[-1], blend)
        w = torch.linspace(0.0, 1.0, blend, device=b.device, dtype=b.dtype).view(1, 1, 1, 1, blend)
        b[:, :, :, :, :blend] = a[:, :, :, :, -blend:] * (1.0 - w) + b[:, :, :, :, :blend] * w
        return b

    @torch.inference_mode()
    def decode_tiled(
        self,
        latents: torch.Tensor,
        tile_sample: int = 512,
        stride_sample: int = 384,
        denormalize: bool = True,
    ) -> torch.Tensor:
        """
        Decode [1, 64, 1, H_lat, W_lat] -> [1, 4, H, W] in [-1, 1].
        Uses overlapping spatial tiles to keep VRAM < 1.5 GiB on 4 GB GPUs.
        """
        dt = next(self.parameters()).dtype
        z = latents.to(device=self.latents_mean.device, dtype=torch.float32)
        if denormalize:
            z = z * self.latents_std + self.latents_mean
        z = z.to(dt)

        _, _, _, lh, lw = z.shape
        sh, sw = lh * self.spatial_compression, lw * self.spatial_compression
        tile_lat = tile_sample // self.spatial_compression
        stride_lat = stride_sample // self.spatial_compression
        blend = tile_sample - stride_sample

        if lh <= tile_lat and lw <= tile_lat:
            dec = self._decode_raw(z)
            return dec.clamp(-1.0, 1.0)[:, :, 0]

        rows = []
        for i in range(0, lh, stride_lat):
            row = []
            for j in range(0, lw, stride_lat):
                tile = z[:, :, :, i : i + tile_lat, j : j + tile_lat]
                dec_tile = self._decode_raw(tile).cpu()
                row.append(dec_tile)
            rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            res_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend_v(rows[i - 1][j], tile, blend)
                if j > 0:
                    tile = self._blend_h(row[j - 1], tile, blend)
                res_row.append(tile[:, :, :, :stride_sample, :stride_sample])
            result_rows.append(torch.cat(res_row, dim=-1))
        dec = torch.cat(result_rows, dim=-2)[:, :, :, :sh, :sw]
        return dec.clamp(-1.0, 1.0)[:, :, 0]


def tensor_to_pil(img_4chw: torch.Tensor, rgba: bool = False) -> Image.Image:
    """Convert [1, 4, H, W] in [-1, 1] to PIL RGB or RGBA image."""
    arr = ((img_4chw[0].float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).numpy()  # [H, W, 4]
    if rgba:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr[:, :, :3], mode="RGB")


def _self_test():
    dev = torch.device("cuda:0")
    vae = QwenImage21VAEDecoder("models/qwen-image-2.1-base-configs/vae/config.json")
    vae.load_safetensors("models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")
    vae = vae.to(device=dev, dtype=torch.bfloat16).eval()

    z = torch.randn(1, 64, 1, 64, 64, device=dev, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    out = vae.decode_tiled(z, tile_sample=512, stride_sample=384)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(dev) / 1024**2
    print(f"VAE Tiled 1024x1024 RGBA decode: {dt:.3f} s | Peak VRAM: {peak_mb:.1f} MiB | Out: {tuple(out.shape)} | finite={torch.isfinite(out).all().item()}")


if __name__ == "__main__":
    _self_test()
