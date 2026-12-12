import shutil
"""
Offline SVDQuant (Rank-32 BF16 Low-Rank Residual + MSE-Clipped W4A4 Signed INT4)
Arena Converter for Qwen-Image-2.1 DiT.

Converts the INT8 ConvRot-256 DiT arena into a 4096-byte O_DIRECT-aligned
`svdquant_w4a4_r32_convrot256` arena (~3.51 GiB for all 32 blocks):
  For each linear weight W_rot [N, K] (already ConvRot-256 rotated):
    1. GPU randomized SVD: U, S, V = svd_lowrank(W_rot, q=rank+16, niter=4)
       U_r = (U[:, :r] * S[:r]) [N, r] BF16
       V_r_rot = V[:, :r].T     [r, K] FP32
       V_r_unrot = (V_r_rot @ H_256^T) [r, K] BF16  (so inference computes X_orig @ V_r_unrot^T directly!)
    2. Residual W_res = W_rot - U_r @ V_r_rot
    3. Per-row MSE-optimal clipping search (alpha in [0.65..1.00]) -> signed INT4 [-8, 7]
       packed as 2 nibbles/byte uint8 [N, K//2] + float32 scale [N].
"""

import argparse
import json
import os
import time
from typing import Tuple

import torch


ALIGN = 4096
TENSOR_ALIGN = 256


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


from src.convrot_int8 import build_regular_hadamard


def _build_h256(device: str) -> torch.Tensor:
    return build_regular_hadamard(256, device=device, dtype=torch.float32)


@torch.no_grad()
def svdquant_pack_weight(
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    h256: torch.Tensor,
    rank: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose W_rot -> (w_s4 [N, K//2] u8, w_s4_scale [N] f32, svd_u [N, r] bf16, svd_v [r, K] bf16)."""
    W = w_i8.float() * w_scale.float().view(-1, 1)
    N, K = W.shape

    U, S, V = torch.svd_lowrank(W, q=rank + 16, niter=4)
    Ur_f = U[:, :rank] * S[:rank].unsqueeze(0)   # [N, r]
    Vr_rot_f = V[:, :rank].T                      # [r, K]

    W_res = W - Ur_f @ Vr_rot_f

    # Unrotate V_r so inference applies V directly to unrotated BF16 activations X_orig!
    # Since H_256 is symmetric orthogonal (H_256^T == H_256), (X_orig @ H) @ (V_orig @ H)^T == X_orig @ V_orig^T.
    Vr_unrot_f = (Vr_rot_f.view(rank, K // 256, 256) @ h256).view(rank, K)

    # MSE-optimal per-row symmetric/asymmetric s4 [-8, 7] clipping search
    w_abs = W_res.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    best_sw = (w_abs / 7.0).squeeze(1)
    best_err = torch.full((N,), float("inf"), device=W.device)
    for alpha in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        sw = (w_abs * alpha) / 7.0
        q = (W_res / sw).round().clamp(-8, 7)
        err = ((W_res - q * sw) ** 2).mean(dim=1)
        mask = err < best_err
        best_err[mask] = err[mask]
        best_sw[mask] = sw.squeeze(1)[mask]

    q_final = (W_res / best_sw.unsqueeze(1)).round().clamp(-8, 7).to(torch.int8)
    lo = (q_final[:, 0::2] & 0x0F).to(torch.uint8)
    hi = (q_final[:, 1::2] & 0x0F).to(torch.uint8)
    w_s4 = (lo | (hi << 4)).contiguous()

    return (
        w_s4,
        best_sw.to(torch.float32).contiguous(),
        Ur_f.to(torch.bfloat16).contiguous(),
        Vr_unrot_f.to(torch.bfloat16).contiguous(),
    )


from src.nf4_arena import quantize_weight_nf4_g128

HYBRID_W4_LAYERS = {"img_mlp.gate_layer", "img_mlp.proj"}


def build_svdquant_w4a4_arena(
    int8_manifest_path: str,
    out_dir: str,
    rank: int = 32,
    mode: str = "hybrid",
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    with open(int8_manifest_path) as f:
        in_man = json.load(f)

    in_base = os.path.dirname(int8_manifest_path)
    in_arena = os.path.join(in_base, in_man["arena_file"])
    in_layout = in_man["layout"]
    in_stride = in_man["block_stride"]
    num_blocks = in_man["num_blocks"]

    quant_weights = {
        it["name"] for it in in_layout
        if it["dtype"] == "I8" and any(x["name"] == it["name"] + "_scale" for x in in_layout)
    }
    quant_scales = {n + "_scale" for n in quant_weights}

    out_layout = []
    cur_off = 0
    for item in in_layout:
        name = item["name"]
        if name in quant_scales:
            continue
        if name in quant_weights:
            N, K = item["shape"]
            prefix = name[:-len(".weight")] if name.endswith(".weight") else name
            use_w4 = (mode == "full") or (prefix in HYBRID_W4_LAYERS)
            if use_w4:
                entries = [
                    (prefix + ".weight_s4", "U8", [N, K // 2], N * (K // 2)),
                    (prefix + ".weight_s4_scale", "F32", [N], N * 4),
                    (prefix + ".svd_u", "BF16", [N, rank], N * rank * 2),
                    (prefix + ".svd_v", "BF16", [rank, K], rank * K * 2),
                ]
            else:
                entries = [
                    (prefix + ".weight_nf4", "U8", [N, K // 2], N * (K // 2)),
                    (prefix + ".weight_gscale", "BF16", [N, K // 128], N * (K // 128) * 2),
                ]
            for ename, edtype, eshape, enbytes in entries:
                cur_off = _align_up(cur_off, TENSOR_ALIGN)
                out_layout.append({
                    "name": ename,
                    "dtype": edtype,
                    "shape": eshape,
                    "offset": cur_off,
                    "nbytes": enbytes,
                })
                cur_off += enbytes
        else:
            cur_off = _align_up(cur_off, TENSOR_ALIGN)
            out_layout.append({
                "name": name,
                "dtype": item["dtype"],
                "shape": item["shape"],
                "offset": cur_off,
                "nbytes": item["nbytes"],
            })
            cur_off += item["nbytes"]

    out_stride = _align_up(cur_off, ALIGN)
    tag = "svdquant_hybrid" if mode == "hybrid" else "svdquant_w4a4"
    out_arena = os.path.join(out_dir, f"dit_blocks_{tag}_arena.bin")

    # Symlink resident BF16 file transparently
    res_src = os.path.abspath(os.path.join(in_base, in_man["resident_file"]))
    res_dst = os.path.join(out_dir, in_man["resident_file"])
    if not os.path.exists(res_dst):
        shutil.copy2(res_src, res_dst)

    in_by_name = {it["name"]: it for it in in_layout}
    out_by_name = {it["name"]: it for it in out_layout}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    h256 = _build_h256(device)

    t0 = time.perf_counter()
    out_buf = bytearray(out_stride)
    with open(in_arena, "rb") as fin, open(out_arena, "wb") as fout:
        for bidx in range(num_blocks):
            raw = bytearray(fin.read(in_stride))
            flat = torch.frombuffer(raw, dtype=torch.uint8)
            for item in in_layout:
                name = item["name"]
                if name in quant_scales:
                    continue
                if name in quant_weights:
                    sc_item = in_by_name[name + "_scale"]
                    w_i8 = flat[item["offset"] : item["offset"] + item["nbytes"]].view(torch.int8).view(item["shape"]).to(device)
                    w_sc = flat[sc_item["offset"] : sc_item["offset"] + sc_item["nbytes"]].view(torch.float32).view(sc_item["shape"]).to(device)
                    prefix = name[:-len(".weight")] if name.endswith(".weight") else name
                    use_w4 = (mode == "full") or (prefix in HYBRID_W4_LAYERS)
                    if use_w4:
                        w_s4, w_s4_sc, svd_u, svd_v = svdquant_pack_weight(w_i8, w_sc, h256, rank=rank)
                        pairs = [
                            (prefix + ".weight_s4", w_s4),
                            (prefix + ".weight_s4_scale", w_s4_sc),
                            (prefix + ".svd_u", svd_u),
                            (prefix + ".svd_v", svd_v),
                        ]
                    else:
                        w_nf4, w_gs = quantize_weight_nf4_g128(w_i8, w_sc)
                        pairs = [
                            (prefix + ".weight_nf4", w_nf4),
                            (prefix + ".weight_gscale", w_gs),
                        ]
                    for ename, tensor in pairs:
                        oe = out_by_name[ename]
                        b_bytes = tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                        assert len(b_bytes) == oe["nbytes"], f"{ename}: {len(b_bytes)} != {oe['nbytes']}"
                        out_buf[oe["offset"] : oe["offset"] + oe["nbytes"]] = b_bytes
                    del w_i8, w_sc, pairs
                else:
                    oe = out_by_name[name]
                    out_buf[oe["offset"] : oe["offset"] + oe["nbytes"]] = raw[item["offset"] : item["offset"] + item["nbytes"]]
            fout.write(out_buf)
            if (bidx + 1) % 8 == 0 or bidx == num_blocks - 1:
                print(f"[SVDQuant-W4A4] Block {bidx + 1}/{num_blocks} packed ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_manifest = os.path.join(out_dir, f"dit_blocks_{tag}_manifest.json")
    qfmt = "svdquant_hybrid_w4a4_r32_convrot256" if mode == "hybrid" else "svdquant_w4a4_r32_convrot256"
    man = {
        "num_blocks": num_blocks,
        "block_stride": out_stride,
        "layout": out_layout,
        "arena_file": f"dit_blocks_{tag}_arena.bin",
        "resident_file": in_man["resident_file"],
        "quant_format": qfmt,
        "svd_rank": rank,
        "mode": mode,
    }
    with open(out_manifest, "w") as f:
        json.dump(man, f, indent=2)
    total_gb = (out_stride * num_blocks) / (1024 ** 3)
    print(f"[SVDQuant-W4A4] Done in {time.perf_counter() - t0:.1f}s -> {out_arena} ({total_gb:.2f} GiB, block_stride={out_stride/1e6:.2f} MB)")
    return out_manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-manifest", default="models/arena_dit/dit_blocks_manifest.json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--mode", choices=["hybrid", "full"], default="hybrid")
    args = ap.parse_args()
    out_dir = args.out_dir or ("models/arena_dit_svdquant_hybrid" if args.mode == "hybrid" else "models/arena_dit_svdquant_w4a4")
    build_svdquant_w4a4_arena(args.in_manifest, out_dir, rank=args.rank, mode=args.mode)
