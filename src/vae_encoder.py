"""
Standalone Low-VRAM Tiled RGBA VAE Encoder for Qwen-Image-2.1 (Image-to-Image / Editing).

Loads `encoder.*` and `conv1.*` directly from `vae/qwen_image_2.1_vae_bf16.safetensors`
and `vae/config.json` (`latents_mean`, `latents_std`) with zero diffusers dependency.
Encodes any RGB or RGBA PIL image into normalized 64-channel latents `[1, 64, 1, H//16, W//16]`
inside < 1.5 GiB VRAM using overlapping spatial tiles.
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from safetensors import safe_open

from src.vae_decoder import AttentionBlock, Conv2dFrom5D, RMSNormChannel, ResidualBlock


class AvgDownShortcut(nn.Module):
    """Exact QwenImage21AvgDown3D residual shortcut (matches diffusers autoencoder_kl_qwenimage21.py)."""

    def __init__(self, in_c: int, out_c: int, factor_t: int = 1, factor_s: int = 2):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert (in_c * self.factor) % out_c == 0
        self.group_size = (in_c * self.factor) // out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, T // ft, H // fs, W // fs)
        x = x.view(B, self.out_c, self.group_size, T // ft, H // fs, W // fs)
        return x.mean(dim=2)


class Downsample2D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Asymmetric right/bottom zero pad matching Wan/QwenImage21 Resample(downsample2d)
        x2d = F.pad(x.squeeze(2), (0, 1, 0, 1), mode="constant", value=0.0)
        return self.conv(x2d).unsqueeze(2)


class DownStage(nn.Module):
    def __init__(self, in_c: int, out_c: int, num_res: int, downsample: bool, temporal_down: bool = False, is_residual: bool = True):
        super().__init__()
        self.res_blocks = nn.ModuleList()
        c = in_c
        for _ in range(num_res):
            self.res_blocks.append(ResidualBlock(c, out_c))
            c = out_c
        self.downsample = Downsample2D(out_c) if downsample else None
        self.shortcut = AvgDownShortcut(in_c, out_c, factor_t=2 if temporal_down else 1, factor_s=2 if downsample else 1) if is_residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for rb in self.res_blocks:
            h = rb(h)
        if self.downsample is not None:
            h = self.downsample(h)
        if self.shortcut is not None:
            h = h + self.shortcut(x)
        return h


class QwenImage21VAEEncoder(nn.Module):
    def __init__(self, config_path: str):
        super().__init__()
        with open(config_path) as f:
            cfg = json.load(f)
        self.z_dim = cfg["z_dim"]
        base_dim = cfg["base_dim"]  # 96
        dim_mult = cfg["dim_mult"]  # [1, 2, 4, 8, 8]
        num_res = cfg["num_res_blocks"]  # 2
        is_residual = cfg.get("is_residual", True)

        self.register_buffer("latents_mean", torch.tensor(cfg["latents_mean"], dtype=torch.float32).view(1, self.z_dim, 1, 1, 1))
        self.register_buffer("latents_std", torch.tensor(cfg["latents_std"], dtype=torch.float32).view(1, self.z_dim, 1, 1, 1))

        dims = [base_dim * m for m in dim_mult]  # [96, 192, 384, 768, 768]
        self.conv1 = Conv2dFrom5D(cfg.get("in_channels", 4), dims[0], 3, padding=1)

        self.downsamples = nn.ModuleList()
        prev_c = dims[0]
        temp_down = cfg.get("temperal_downsample", [False, True, True, True])
        for i, out_c in enumerate(dims):
            has_down = i < len(dims) - 1
            t_down = bool(temp_down[i]) if (has_down and i < len(temp_down)) else False
            self.downsamples.append(DownStage(prev_c, out_c, num_res=num_res, downsample=has_down, temporal_down=t_down, is_residual=is_residual))
            prev_c = out_c

        self.mid_block1 = ResidualBlock(dims[-1], dims[-1])
        self.mid_attn = AttentionBlock(dims[-1])
        self.mid_block2 = ResidualBlock(dims[-1], dims[-1])

        self.head_norm = RMSNormChannel(dims[-1], (dims[-1], 1, 1, 1))
        self.head_conv = Conv2dFrom5D(dims[-1], self.z_dim * 2, 3, padding=1)
        self.quant_conv = Conv2dFrom5D(self.z_dim * 2, self.z_dim * 2, 1, padding=0)

    def load_safetensors(self, path: str):
        with safe_open(path, framework="pt", device="cpu") as sf:
            def _load_c3d(mod: Conv2dFrom5D, prefix: str):
                w = sf.get_tensor(f"{prefix}.weight")
                if w.ndim == 5:
                    w = w[:, :, 0, :, :]
                mod.conv.weight.data.copy_(w)
                mod.conv.bias.data.copy_(sf.get_tensor(f"{prefix}.bias"))

            def _load_res(rb: ResidualBlock, prefix: str):
                rb.norm1.gamma.data.copy_(sf.get_tensor(f"{prefix}.residual.0.gamma"))
                _load_c3d(rb.conv1, f"{prefix}.residual.2")
                rb.norm2.gamma.data.copy_(sf.get_tensor(f"{prefix}.residual.3.gamma"))
                _load_c3d(rb.conv2, f"{prefix}.residual.6")
                if isinstance(rb.shortcut, Conv2dFrom5D):
                    _load_c3d(rb.shortcut, f"{prefix}.shortcut")

            _load_c3d(self.conv1, "encoder.conv1")
            for i, stage in enumerate(self.downsamples):
                for j, rb in enumerate(stage.res_blocks):
                    _load_res(rb, f"encoder.downsamples.{i}.downsamples.{j}")
                if stage.downsample is not None:
                    dp = f"encoder.downsamples.{i}.downsamples.{len(stage.res_blocks)}.resample.1"
                    stage.downsample.conv.weight.data.copy_(sf.get_tensor(f"{dp}.weight"))
                    stage.downsample.conv.bias.data.copy_(sf.get_tensor(f"{dp}.bias"))

            _load_res(self.mid_block1, "encoder.middle.0")
            self.mid_attn.norm.gamma.data.copy_(sf.get_tensor("encoder.middle.1.norm.gamma"))
            self.mid_attn.to_qkv.weight.data.copy_(sf.get_tensor("encoder.middle.1.to_qkv.weight"))
            self.mid_attn.to_qkv.bias.data.copy_(sf.get_tensor("encoder.middle.1.to_qkv.bias"))
            self.mid_attn.proj.weight.data.copy_(sf.get_tensor("encoder.middle.1.proj.weight"))
            self.mid_attn.proj.bias.data.copy_(sf.get_tensor("encoder.middle.1.proj.bias"))
            _load_res(self.mid_block2, "encoder.middle.2")

            self.head_norm.gamma.data.copy_(sf.get_tensor("encoder.head.0.gamma"))
            _load_c3d(self.head_conv, "encoder.head.2")
            _load_c3d(self.quant_conv, "conv1")

    @torch.inference_mode()
    def encode_tensor(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Encode [1, 4, 1, H, W] in [-1, 1] -> [1, 64, 1, H//16, W//16] (mean)."""
        h = self.conv1(x)
        for stage in self.downsamples:
            h = stage(h)
        h = self.mid_block1(h)
        h = self.mid_attn(h)
        h = self.mid_block2(h)
        h = self.head_conv(F.silu(self.head_norm(h)))
        h = self.quant_conv(h)
        mean, _ = torch.chunk(h, 2, dim=1)
        if normalize:
            mean = (mean.float() - self.latents_mean) / self.latents_std
            mean = mean.to(x.dtype)
        return mean

    @torch.inference_mode()
    def encode_tiled(
        self,
        img_rgba_5d: torch.Tensor,
        tile_sample: int = 512,
        stride_sample: int = 384,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Overlapping tiled VAE encode keeping VRAM < 1.5 GiB."""
        _, _, _, H, W = img_rgba_5d.shape
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if H <= tile_sample and W <= tile_sample:
            return self.encode_tensor(img_rgba_5d.to(device=device, dtype=dtype), normalize=normalize).cpu()

        scale = 16
        lh, lw = H // scale, W // scale
        out = torch.zeros((1, self.z_dim, 1, lh, lw), dtype=torch.float32, device="cpu")
        weight = torch.zeros((1, 1, 1, lh, lw), dtype=torch.float32, device="cpu")

        def _starts(total, tile, stride):
            pts = list(range(0, max(1, total - tile + 1), stride))
            if pts[-1] + tile < total:
                pts.append(total - tile)
            return pts

        ys = _starts(H, tile_sample, stride_sample)
        xs = _starts(W, tile_sample, stride_sample)

        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(y0 + tile_sample, H), min(x0 + tile_sample, W)
                tile = img_rgba_5d[:, :, :, y0:y1, x0:x1].to(device=device, dtype=dtype)
                z = self.encode_tensor(tile, normalize=normalize).float().cpu()
                ly0, ly1 = y0 // scale, y1 // scale
                lx0, lx1 = x0 // scale, x1 // scale
                th, tw = ly1 - ly0, lx1 - lx0
                # Smooth linear feathering in latent space
                wy = torch.ones(th, dtype=torch.float32)
                wx = torch.ones(tw, dtype=torch.float32)
                blend = max(1, (tile_sample - stride_sample) // (2 * scale))
                if y0 > 0:
                    wy[:blend] = torch.linspace(0.05, 1.0, blend)
                if y1 < H:
                    wy[-blend:] = torch.linspace(1.0, 0.05, blend)
                if x0 > 0:
                    wx[:blend] = torch.linspace(0.05, 1.0, blend)
                if x1 < W:
                    wx[-blend:] = torch.linspace(1.0, 0.05, blend)
                w2d = (wy[:, None] * wx[None, :]).view(1, 1, 1, th, tw)
                out[:, :, :, ly0:ly1, lx0:lx1] += z * w2d
                weight[:, :, :, ly0:ly1, lx0:lx1] += w2d
                del tile, z

        return (out / weight.clamp(min=1e-6)).to(dtype)


def pil_to_vae_tensor(im: Image.Image, width: int, height: int) -> torch.Tensor:
    """Resize/convert PIL image (RGB or RGBA) -> [1, 4, 1, H, W] float32 in [-1, 1]."""
    im_rgba = im.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(im_rgba, dtype=np.float32) / 127.5 - 1.0  # [H, W, 4] in [-1, 1]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).contiguous()  # [1, 4, 1, H, W]
    return t


if __name__ == "__main__":
    import time
    from src.vae_decoder import QwenImage21VAEDecoder, tensor_to_pil
    from src.phase4_pareto import compute_psnr_ssim

    vae_cfg = "models/qwen-image-2.1-base-configs/vae/config.json"
    vae_st = "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors"
    ref_img = "outputs/baseline_int8_convrot/typo_book_cover.png"

    im = Image.open(ref_img)
    x = pil_to_vae_tensor(im, 1024, 1024)

    enc = QwenImage21VAEEncoder(vae_cfg)
    enc.load_safetensors(vae_st)
    enc = enc.to(device="cuda:0", dtype=torch.bfloat16).eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    z = enc.encode_tiled(x, tile_sample=512, stride_sample=384, normalize=True)
    torch.cuda.synchronize()
    enc_s = time.perf_counter() - t0
    enc_vram = torch.cuda.max_memory_allocated() / 1024**2
    del enc; torch.cuda.empty_cache()

    dec = QwenImage21VAEDecoder(vae_cfg)
    dec.load_safetensors(vae_st)
    dec = dec.to(device="cuda:0", dtype=torch.bfloat16).eval()
    rec = dec.decode_tiled(z, tile_sample=512, stride_sample=384, denormalize=True)
    del dec; torch.cuda.empty_cache()

    out_p = "outputs/phase7_diag/vae_roundtrip.png"
    tensor_to_pil(rec, rgba=False).save(out_p)
    psnr, ssim = compute_psnr_ssim(ref_img, out_p)
    print(f"VAE Encode->Decode 1024^2 round-trip: enc_s={enc_s:.2f}s, enc_vram={enc_vram:.1f} MiB, z.shape={tuple(z.shape)}, PSNR={psnr:.2f} dB, SSIM={ssim:.4f}")
