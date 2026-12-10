"""
Generic GGUF (Q4_K / Q6_K / Q8_0 / BF16 / F16 / F32) -> ConvRot-256 NF4 Arena Packer.

Converts any `qwen_image21` GGUF checkpoint (e.g. `qwen-image-2.1-Q4_K_M.gguf`) into
our 4K-aligned `nf4_g128_convrot256` NVMe O_DIRECT arena + `dit_resident_bf16.pt`
with zero external `gguf` or `llama.cpp` dependencies, keeping host RAM < 1.5 GiB.
"""

import json
import os
import struct
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.arena_streamer import ALIGN, _align_up
from src.convrot_int8 import build_regular_hadamard
from src.nf4_arena import DIT_QUANT_PREFIXES, NF4_GROUP_SIZE, NF4_MIDPOINTS

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, t: int):
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return struct.unpack("<?", f.read(1))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        return [_read_val(f, et) for _ in range(cnt)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type: {t}")


def parse_gguf_header(path: str) -> Tuple[dict, Dict[str, dict], int]:
    """Return (metadata_kv, tensors_by_name, data_base_offset)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {ver}")
        kvs = {}
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = _read_val(f, vt)

        tensors = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            # GGUF dims are stored inner-first (ne[0]=K, ne[1]=N) -> reverse to PyTorch [N, K]
            dims_gguf = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            shape = list(reversed(dims_gguf))
            gtype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = {"shape": shape, "gtype": gtype, "offset": off}

        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_base = (pos + align - 1) & ~(align - 1)
    return kvs, tensors, data_base


def dequant_q4_k(raw: bytes, shape: List[int], device: str = "cuda:0") -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q4_K (144 bytes / 256 elems) -> float32 on device."""
    numel = 1
    for s in shape:
        numel *= s
    assert numel % 256 == 0
    nb = numel // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
    t = torch.from_numpy(arr.copy()).to(device)

    d = t[:, 0:2].contiguous().view(torch.float16).float()      # [nb, 1]
    dmin = t[:, 2:4].contiguous().view(torch.float16).float()   # [nb, 1]
    sc_raw = t[:, 4:16].to(torch.int32)                         # [nb, 12]
    qs = t[:, 16:144].to(torch.int32).view(nb, 4, 32)           # [nb, 4, 32]

    # Unpack 8 6-bit scales and 8 6-bit mins
    sc = torch.empty((nb, 8), device=device, dtype=torch.float32)
    mn = torch.empty((nb, 8), device=device, dtype=torch.float32)
    sc[:, 0:4] = (sc_raw[:, 0:4] & 0x3F).float()
    mn[:, 0:4] = (sc_raw[:, 4:8] & 0x3F).float()
    sc[:, 4:8] = ((sc_raw[:, 8:12] & 0x0F) | ((sc_raw[:, 0:4] >> 6) << 4)).float()
    mn[:, 4:8] = ((sc_raw[:, 8:12] >> 4) | ((sc_raw[:, 4:8] >> 6) << 4)).float()

    # 4 chunks of 32 bytes -> 4 pairs of 32-element sub-blocks (low nibble, high nibble)
    q_lo = (qs & 0x0F).float()          # [nb, 4, 32]
    q_hi = ((qs >> 4) & 0x0F).float()   # [nb, 4, 32]

    sc_even = (d * sc[:, 0::2]).unsqueeze(-1)     # [nb, 4, 1]
    mn_even = (dmin * mn[:, 0::2]).unsqueeze(-1)  # [nb, 4, 1]
    sc_odd = (d * sc[:, 1::2]).unsqueeze(-1)      # [nb, 4, 1]
    mn_odd = (dmin * mn[:, 1::2]).unsqueeze(-1)   # [nb, 4, 1]

    v_even = sc_even * q_lo - mn_even   # [nb, 4, 32]
    v_odd = sc_odd * q_hi - mn_odd      # [nb, 4, 32]
    out = torch.stack([v_even, v_odd], dim=2).reshape(shape)  # [nb, 4, 2, 32] -> [nb, 256]
    return out


def dequant_q6_k(raw: bytes, shape: List[int], device: str = "cuda:0") -> torch.Tensor:
    """Vectorized PyTorch dequantization of GGML Q6_K (210 bytes / 256 elems) -> float32 on device."""
    numel = 1
    for s in shape:
        numel *= s
    assert numel % 256 == 0
    nb = numel // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
    t = torch.from_numpy(arr.copy()).to(device)

    ql = t[:, 0:128].to(torch.int32).view(nb, 2, 64)      # [nb, 2, 64]
    qh = t[:, 128:192].to(torch.int32).view(nb, 2, 32)    # [nb, 2, 32]
    scales = t[:, 192:208].view(torch.int8).float().view(nb, 2, 8)  # [nb, 2, 8]
    d = t[:, 208:210].contiguous().view(torch.float16).float().view(nb, 1, 1)

    ql0 = ql[:, :, 0:32]   # [nb, 2, 32]
    ql1 = ql[:, :, 32:64]  # [nb, 2, 32]

    q1 = ((ql0 & 0x0F) | (((qh >> 0) & 0x03) << 4) - 32).float()
    q2 = ((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4) - 32).float()
    q3 = (((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4) - 32).float()
    q4 = (((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4) - 32).float()

    # Each 32-element group splits into l=0..15 (scale is+0) and l=16..31 (scale is+1)
    s_eff = (d * scales).view(nb, 2, 4, 2)  # [nb, 2, 4_quarters, 2_halves]
    q_all = torch.stack([q1, q2, q3, q4], dim=2).view(nb, 2, 4, 2, 16)
    v_all = (q_all * s_eff.unsqueeze(-1)).reshape(shape)
    return v_all


def read_gguf_tensor_f32(f, data_base: int, info: dict, device: str = "cuda:0") -> torch.Tensor:
    shape = info["shape"]
    gtype = info["gtype"]
    numel = 1
    for s in shape:
        numel *= s
    f.seek(data_base + info["offset"])
    if gtype == GGML_TYPE_F32:
        raw = f.read(numel * 4)
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(shape).to(device)
    if gtype == GGML_TYPE_F16:
        raw = f.read(numel * 2)
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).view(shape).to(device).float()
    if gtype == GGML_TYPE_BF16:
        raw = f.read(numel * 2)
        u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(u16).view(torch.bfloat16).view(shape).to(device).float()
    if gtype == GGML_TYPE_Q4_K:
        raw = f.read((numel // 256) * 144)
        return dequant_q4_k(raw, shape, device=device)
    if gtype == GGML_TYPE_Q6_K:
        raw = f.read((numel // 256) * 210)
        return dequant_q6_k(raw, shape, device=device)
    if gtype == GGML_TYPE_Q8_0:
        nb = numel // 32
        raw = f.read(nb * 34)
        arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        t = torch.from_numpy(arr.copy()).to(device)
        d = t[:, 0:2].contiguous().view(torch.float16).float()
        qs = t[:, 2:34].view(torch.int8).float()
        return (d * qs).reshape(shape)
    raise ValueError(f"Unsupported GGML type {gtype}")


def pack_gguf_to_nf4_arena(gguf_path: str, out_dir: str, num_blocks: int = 32) -> str:
    """Convert a `qwen_image21` GGUF checkpoint -> ConvRot-256 NF4 arena + resident BF16."""
    os.makedirs(out_dir, exist_ok=True)
    kvs, tensors, data_base = parse_gguf_header(gguf_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    h256 = build_regular_hadamard(256, device=device, dtype=torch.float32)
    mids = torch.tensor(NF4_MIDPOINTS, device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    resident = {}
    with open(gguf_path, "rb") as f:
        # 1. Resident non-block tensors -> BF16
        for name, info in tensors.items():
            if not name.startswith("transformer_blocks."):
                t = read_gguf_tensor_f32(f, data_base, info, device="cpu").to(torch.bfloat16).contiguous()
                resident[name] = t
        res_path = os.path.join(out_dir, "dit_resident_bf16.pt")
        torch.save(resident, res_path)
        del resident

        # 2. Build NF4 block layout matching DitEngine (`norm_q`, `norm_k`, + 7 NF4 weights/gscales)
        b0_names = sorted(
            n[len("transformer_blocks.0.") :]
            for n in tensors
            if n.startswith("transformer_blocks.0.")
        )
        quant_weights = {f"{p}.weight" for p in DIT_QUANT_PREFIXES}
        layout = []
        cur_off = 0
        for sub in b0_names:
            info = tensors[f"transformer_blocks.0.{sub}"]
            if sub in quant_weights:
                N, K = info["shape"]
                cur_off = _align_up(cur_off, 16)
                nb_p = N * (K // 2)
                layout.append({"name": sub + "_nf4", "dtype": "U8", "shape": [N, K // 2], "offset": cur_off, "nbytes": nb_p})
                cur_off += nb_p
                cur_off = _align_up(cur_off, 16)
                nb_s = N * (K // NF4_GROUP_SIZE) * 2
                layout.append({"name": sub + "_gscale", "dtype": "BF16", "shape": [N, K // NF4_GROUP_SIZE], "offset": cur_off, "nbytes": nb_s})
                cur_off += nb_s
            else:
                cur_off = _align_up(cur_off, 16)
                numel = 1
                for s in info["shape"]:
                    numel *= s
                nb = numel * 2  # BF16
                layout.append({"name": sub, "dtype": "BF16", "shape": info["shape"], "offset": cur_off, "nbytes": nb})
                cur_off += nb

        stride = _align_up(cur_off, ALIGN)
        by_name = {it["name"]: it for it in layout}
        arena_path = os.path.join(out_dir, "dit_blocks_nf4_arena.bin")
        buf = bytearray(stride)

        with open(arena_path, "wb") as fout:
            for bidx in range(num_blocks):
                for sub in b0_names:
                    full_name = f"transformer_blocks.{bidx}.{sub}"
                    w_f = read_gguf_tensor_f32(f, data_base, tensors[full_name], device=device)
                    if sub in quant_weights:
                        N, K = w_f.shape
                        # Apply ConvRot-256 Hadamard rotation along K before NF4 quantization
                        w_rot = (w_f.view(N, K // 256, 256) @ h256).view(N, K)
                        w_g = w_rot.view(N, K // NF4_GROUP_SIZE, NF4_GROUP_SIZE)
                        g_scale = w_g.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
                        w_norm = (w_g / g_scale).view(N, K)
                        idx = torch.bucketize(w_norm, mids).to(torch.uint8)
                        packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).contiguous()
                        scales_bf16 = g_scale.squeeze(-1).to(torch.bfloat16).contiguous()

                        po = by_name[sub + "_nf4"]
                        so = by_name[sub + "_gscale"]
                        buf[po["offset"] : po["offset"] + po["nbytes"]] = packed.cpu().view(-1).numpy().tobytes()
                        buf[so["offset"] : so["offset"] + so["nbytes"]] = scales_bf16.cpu().view(torch.uint8).view(-1).numpy().tobytes()
                        del w_rot, w_g, g_scale, w_norm, idx, packed, scales_bf16
                    else:
                        oo = by_name[sub]
                        w_bf16 = w_f.to(torch.bfloat16).contiguous().cpu()
                        buf[oo["offset"] : oo["offset"] + oo["nbytes"]] = w_bf16.view(torch.uint8).view(-1).numpy().tobytes()
                    del w_f
                fout.write(buf)
                if (bidx + 1) % 8 == 0:
                    print(f"  packed {bidx + 1}/{num_blocks} blocks ({time.perf_counter()-t0:.1f}s)", flush=True)
            fout.flush()
            os.fsync(fout.fileno())

    manifest = {
        "num_blocks": num_blocks,
        "block_stride": stride,
        "layout": layout,
        "arena_file": "dit_blocks_nf4_arena.bin",
        "resident_file": "dit_resident_bf16.pt",
        "quant_format": "nf4_g128_convrot256",
        "group_size": NF4_GROUP_SIZE,
        "source_gguf": os.path.basename(gguf_path),
    }
    man_path = os.path.join(out_dir, "dit_blocks_nf4_manifest.json")
    with open(man_path, "w") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"Packed GGUF -> {arena_path} ({stride * num_blocks / 1024**3:.2f} GiB) in {time.perf_counter()-t0:.2f}s", flush=True)
    return man_path
