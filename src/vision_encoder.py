"""
Milestone 5 (v0.7.0): Zero-Torchvision Qwen3-VL Vision Tower for True TI2I Editing.

Loads ONLY the 351 `model.visual.*` BF16 tensors (~1.07 GiB) directly from
`qwen3vl_8b_int8_convrot.safetensors` into `Qwen3VLVisionModel`, computes
`(image_embeds, deepstack_features)` in ~0.2 s on a 4 GB GPU, and immediately
unloads the vision tower so 0 MiB remains in VRAM during 36-layer text streaming.
"""

import gc
import json
import math
import os
import struct
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
from transformers import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def _smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 256 * 256,
    max_pixels: int = 512 * 512,
) -> Tuple[int, int]:
    """Resize (height, width) to multiples of `factor` within [min_pixels, max_pixels]."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def preprocess_qwen3vl_image(
    image: Image.Image,
    max_pixels: int = 512 * 512,
    min_pixels: int = 256 * 256,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure PIL + PyTorch Qwen3-VL image preprocessor (zero torchvision dependency).

    Matches `Qwen2VLImageProcessorFast` with `image_mean=[0.5]*3`, `image_std=[0.5]*3`,
    `patch_size=16`, `merge_size=2`, `temporal_patch_size=2`.

    Returns:
      - pixel_values: float32 tensor of shape `(grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)`
      - grid_thw: int64 tensor of shape `(1, 3)` containing `[[1, grid_h, grid_w]]`
    """
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    factor = patch_size * merge_size
    new_h, new_w = _smart_resize(orig_h, orig_w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    if (new_w, new_h) != (orig_w, orig_h):
        rgb = rgb.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32)  # [H, W, 3]
    arr = (arr / 255.0 - 0.5) / 0.5  # [-1, 1]
    chw = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]

    # Duplicate temporally to temporal_patch_size frames -> [T, C, H, W]
    frames = chw.unsqueeze(0).repeat(temporal_patch_size, 1, 1, 1)
    grid_t = frames.shape[0] // temporal_patch_size  # 1
    grid_h = new_h // patch_size
    grid_w = new_w // patch_size

    # Reshape in exact Qwen2/3-VL spatial merge order
    patches = frames.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    pixel_values = patches.reshape(
        grid_t * grid_h * grid_w,
        3 * temporal_patch_size * patch_size * patch_size,
    )
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.int64)
    return pixel_values, grid_thw


def _load_visual_state_dict(safetensors_path: str) -> dict:
    """Read ONLY `model.visual.*` BF16 tensors from the combined Qwen3-VL safetensors file."""
    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }
    state = {}
    with open(safetensors_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for k, meta in hdr.items():
            if not k.startswith("model.visual."):
                continue
            sub_k = k[len("model.visual.") :]
            off0, off1 = meta["data_offsets"]
            f.seek(data_base + off0)
            raw = bytearray(f.read(off1 - off0))
            dt = dtype_map[meta["dtype"]]
            state[sub_k] = torch.frombuffer(raw, dtype=dt).view(meta["shape"]).clone()
    return state


@torch.inference_mode()
def encode_vision_tokens(
    safetensors_path: str,
    text_encoder_config_path: str,
    image: Image.Image,
    device: str = "cuda:0",
    max_pixels: int = 512 * 512,
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
    """
    Encode a reference PIL image with Qwen3-VL's 27-block BF16 vision tower (`~1.07 GiB` VRAM),
    then immediately unload the vision tower.

    Returns CPU BF16 tensors:
      - image_embeds: `[N_vis, 4096]`
      - deepstack_features: list of 3 tensors `[N_vis, 4096]` (for text layers 0, 1, 2)
      - grid_thw: `[1, 3]` int64
    """
    pixel_values, grid_thw = preprocess_qwen3vl_image(image, max_pixels=max_pixels)

    cfg = Qwen3VLConfig.from_json_file(text_encoder_config_path)
    dev = torch.device(device)
    vision = Qwen3VLVisionModel(cfg.vision_config).to(dtype=torch.bfloat16)
    state = _load_visual_state_dict(safetensors_path)
    missing, unexpected = vision.load_state_dict(state, strict=True)
    del state
    vision = vision.to(dev).eval()

    try:
        out = vision(
            pixel_values.to(device=dev, dtype=torch.bfloat16),
            grid_thw=grid_thw.to(device=dev),
            return_dict=True,
        )
        image_embeds = out.pooler_output.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        deepstack = [
            feat.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            for feat in (out.deepstack_features or [])
        ]
    finally:
        del vision
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return image_embeds, deepstack, grid_thw
