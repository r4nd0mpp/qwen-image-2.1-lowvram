"""
Phase 4: Algorithmic Acceleration, Pareto Frontier Sweep, Quality Scoring, & 20-Run Soak Test.

Evaluates operating points on `eval/prompts.json` against the 8-step INT8 ConvRot reference:
  - 6step_turbo            : 6-step Turbo schedule (6 DiT passes)
  - 4step_turbo            : 4-step Turbo schedule (4 DiT passes)
  - 8step_taylorseer_skip2 : 8-step schedule, TaylorSeer 1st-order velocity extrapolation on steps 3 & 5 (6 DiT passes)
  - 8step_taylorseer_skip3 : 8-step schedule, TaylorSeer 1st-order velocity extrapolation on steps 2, 4, 6 (5 DiT passes)
  - 512_draft_8step        : 512x512 8-step rapid draft mode

Metrics per operating point:
  - Speed: denoise_s, vae_s, total_s, speedup vs 8-step ref
  - Memory: peak VRAM, RSS, swap
  - Quality vs 8-step ref: PSNR (dB), SSIM, typography OCR keyword hit rate (via tesseract)
  - Stability (--soak N): N consecutive runs with p50/p95/p99 latency, VRAM drift, swap delta, GPU temp/clocks.
"""

import argparse
import gc
import json
import math
import os
import subprocess
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.dit_engine import QwenImage21DiTEngine, SAMPLE_SIGMAS_TURBO
from src.generate import ensure_arenas, get_rss_swap_mb
from src.text_encoder import Qwen3VLStreamingTextEncoder
from src.vae_decoder import QwenImage21VAEDecoder, tensor_to_pil


OCR_KEYWORDS = {
    "typo_cafe_sign": ["MORNING", "ROAST", "ESPRESSO", "FLAT", "WHITE", "MATCHA", "6PM"],
    "typo_book_cover": ["ARCHITECTURAL", "ACOUSTICS", "SYMPOSIUM", "2026", "ZURICH"],
}


def compute_psnr_ssim(ref_path: str, cand_path: str) -> Tuple[float, float]:
    ref_im = Image.open(ref_path).convert("RGB")
    cand_im = Image.open(cand_path).convert("RGB")
    if cand_im.size != ref_im.size:
        cand_im = cand_im.resize(ref_im.size, Image.BICUBIC)
    a = torch.from_numpy(np.array(ref_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    b = torch.from_numpy(np.array(cand_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    mse = F.mse_loss(a, b).item()
    psnr = 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)

    # 11x11 Gaussian SSIM
    coords = torch.arange(11, dtype=torch.float32) - 5.0
    g1 = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g1 = g1 / g1.sum()
    win = (g1[:, None] * g1[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    mu_a = F.conv2d(a, win, padding=5, groups=3)
    mu_b = F.conv2d(b, win, padding=5, groups=3)
    sig_a = F.conv2d(a * a, win, padding=5, groups=3) - mu_a * mu_a
    sig_b = F.conv2d(b * b, win, padding=5, groups=3) - mu_b * mu_b
    sig_ab = F.conv2d(a * b, win, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sig_a + sig_b + c2))
    return float(psnr), float(ssim_map.mean().item())


def check_ocr_recall(img_path: str, prompt_id: str) -> Optional[float]:
    if prompt_id not in OCR_KEYWORDS:
        return None
    try:
        out = subprocess.check_output(["tesseract", img_path, "stdout"], stderr=subprocess.DEVNULL, text=True).upper()
    except Exception:
        return None
    kws = OCR_KEYWORDS[prompt_id]
    hits = sum(1 for kw in kws if kw in out)
    return hits / len(kws)


@torch.inference_mode()
def sample_turbo_taylorseer(
    dit: QwenImage21DiTEngine,
    encoder_hidden_states: torch.Tensor,
    height: int = 1024,
    width: int = 1024,
    seed: int = 1001,
    sigmas: Optional[List[float]] = None,
    skip_steps: Optional[Set[int]] = None,
) -> Tuple[torch.Tensor, dict]:
    """
    FlowMatch Euler sampler with 1st-order TaylorSeer velocity extrapolation on `skip_steps`.
    Never skips step 0 (prefix KV cache prefill) or the final step.
    """
    img_h, img_w = height // 16, width // 16
    M_img = img_h * img_w
    sigmas = list(sigmas or SAMPLE_SIGMAS_TURBO)
    sigmas_z = sigmas + [0.0]
    skip_steps = set(skip_steps or ())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((1, 1, 64, img_h, img_w), generator=gen, dtype=dit.dtype).to(dit.device)
    latents = latents.view(1, 64, M_img).transpose(1, 2).contiguous()

    preproj_txt = dit._txt_in(encoder_hidden_states.to(dit.device, dit.dtype))
    kv_cache = [None] * dit.num_layers

    torch.cuda.reset_peak_memory_stats(dit.device)
    step_times = []
    dit_passes = 0
    prev_v = None
    prev_sigma = None
    dv_dsigma = None

    t_start = time.perf_counter()
    for i, sigma in enumerate(sigmas):
        t0 = time.perf_counter()
        can_skip = (i in skip_steps) and (i > 0) and (i < len(sigmas) - 1) and (prev_v is not None)
        if can_skip:
            if dv_dsigma is not None:
                noise_pred = (prev_v + dv_dsigma * (sigma - prev_sigma)).to(dit.dtype)
            else:
                noise_pred = prev_v.to(dit.dtype)
        else:
            kv_mode = "extract" if i == 0 else "cached"
            noise_pred = dit.forward_step(
                latents=latents,
                encoder_hidden_states=encoder_hidden_states,
                timestep_val=sigma,
                img_h=img_h,
                img_w=img_w,
                kv_cache=kv_cache,
                kv_cache_mode=kv_mode,
                preprojected_txt=preproj_txt,
            )
            dit_passes += 1
            cur_v = noise_pred.float()
            if prev_v is not None and abs(sigma - prev_sigma) > 1e-6:
                dv_dsigma = (cur_v - prev_v) / (sigma - prev_sigma)
            prev_v = cur_v
            prev_sigma = sigma

        dt = sigmas_z[i + 1] - sigma
        latents = (latents.float() + dt * noise_pred.float()).to(dit.dtype)
        torch.cuda.synchronize(dit.device)
        step_times.append(time.perf_counter() - t0)
        if progress_cb is not None:
            progress_cb('Denoising', i + 1, len(sigmas), f'step {i + 1}/{len(sigmas)}')

    total_s = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(dit.device) / 1024**2
    latents_5d = latents.transpose(1, 2).reshape(1, 64, 1, img_h, img_w).contiguous()
    return latents_5d, {
        "total_denoise_s": total_s,
        "dit_passes": dit_passes,
        "step_times_s": step_times,
        "peak_vram_mb": peak_vram_mb,
    }


def query_gpu_telemetry() -> Dict[str, float]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    temp, gr, pwr = [float(x.strip()) for x in out.split(",")]
    return {"temp_c": temp, "gr_mhz": gr, "power_w": pwr}


def run_pareto_sweep(prompts_file: str, ref_dir: str, out_root: str, limit: int = 0):
    base_dir = os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    dit_manifest, te_manifest = ensure_arenas(base_dir)
    tok_dir = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/processor")
    vae_cfg = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/vae/config.json")
    vae_st = os.path.join(base_dir, "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")

    with open(prompts_file) as f:
        prompts = json.load(f)
    if limit > 0:
        prompts = prompts[:limit]

    # Load cached text embeddings (all 10 cached by Phase 2 baseline)
    te = Qwen3VLStreamingTextEncoder(te_manifest, tok_dir, cache_dir=os.path.join(base_dir, "outputs/prompt_cache"))
    embeds = {}
    for item in prompts:
        emb, _, _ = te.encode_prompt(item["prompt"], use_cache=True)
        embeds[item["id"]] = emb
    del te
    gc.collect()
    torch.cuda.empty_cache()

    configs = [
        {
            "name": "8step_taylorseer_skip2",
            "sigmas": SAMPLE_SIGMAS_TURBO,
            "skip_steps": {3, 5},
            "res": 1024,
        },
        {
            "name": "8step_taylorseer_skip3",
            "sigmas": SAMPLE_SIGMAS_TURBO,
            "skip_steps": {2, 4, 6},
            "res": 1024,
        },
        {
            "name": "6step_turbo",
            "sigmas": [1.0, 0.965, 0.92, 0.85, 0.70, 0.41],
            "skip_steps": set(),
            "res": 1024,
        },
        {
            "name": "4step_turbo",
            "sigmas": [1.0, 0.92, 0.75, 0.41],
            "skip_steps": set(),
            "res": 1024,
        },
        {
            "name": "512_draft_8step",
            "sigmas": SAMPLE_SIGMAS_TURBO,
            "skip_steps": set(),
            "res": 512,
        },
    ]

    summary = []
    # Run all DiT configs first, save latents to CPU, then decode all via VAE
    all_latents = {}
    dit = QwenImage21DiTEngine(dit_manifest, device="cuda:0", host_ring_slots=4)
    for cfg in configs:
        cname = cfg["name"]
        all_latents[cname] = []
        for item in prompts:
            lat, stats = sample_turbo_taylorseer(
                dit,
                embeds[item["id"]],
                height=cfg["res"],
                width=cfg["res"],
                seed=item["seed"],
                sigmas=cfg["sigmas"],
                skip_steps=cfg["skip_steps"],
            )
            rss, swap = get_rss_swap_mb()
            all_latents[cname].append((item, lat.cpu(), stats, rss, swap))
            print(
                f"[{cname:22s}] {item['id']:26s} | {stats['total_denoise_s']:5.2f}s ({stats['dit_passes']} passes) | VRAM={stats['peak_vram_mb']:.0f} MiB",
                flush=True,
            )
    dit.close()
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    vae = QwenImage21VAEDecoder(vae_cfg)
    vae.load_safetensors(vae_st)
    vae = vae.to(device="cuda:0", dtype=torch.bfloat16).eval()

    for cfg in configs:
        cname = cfg["name"]
        cdir = os.path.join(out_root, cname)
        os.makedirs(cdir, exist_ok=True)
        psnrs, ssims, ocrs, den_ts, vae_ts, vrams = [], [], [], [], [], []
        for item, lat, stats, rss, swap in all_latents[cname]:
            t0 = time.perf_counter()
            img_t = vae.decode_tiled(lat, tile_sample=512, stride_sample=384, denormalize=True)
            torch.cuda.synchronize("cuda:0")
            vae_s = time.perf_counter() - t0
            out_png = os.path.join(cdir, f"{item['id']}.png")
            tensor_to_pil(img_t, rgba=bool(item.get("rgba", False))).save(out_png)

            ref_png = os.path.join(ref_dir, f"{item['id']}.png")
            if os.path.exists(ref_png):
                psnr, ssim = compute_psnr_ssim(ref_png, out_png)
                psnrs.append(psnr)
                ssims.append(ssim)
            ocr = check_ocr_recall(out_png, item["id"])
            if ocr is not None:
                ocrs.append(ocr)
            den_ts.append(stats["total_denoise_s"])
            vae_ts.append(vae_s)
            vrams.append(stats["peak_vram_mb"])

        row = {
            "config": cname,
            "resolution": cfg["res"],
            "dit_passes": len(cfg["sigmas"]) - len(cfg["skip_steps"]),
            "mean_denoise_s": round(float(np.mean(den_ts)), 3),
            "mean_vae_s": round(float(np.mean(vae_ts)), 3),
            "mean_total_s": round(float(np.mean(den_ts) + np.mean(vae_ts)), 3),
            "peak_vram_mb": round(float(np.max(vrams)), 1),
            "mean_psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else None,
            "mean_ssim": round(float(np.mean(ssims)), 4) if ssims else None,
            "ocr_recall": round(float(np.mean(ocrs)), 3) if ocrs else None,
        }
        summary.append(row)
        print("SUMMARY:", json.dumps(row), flush=True)

    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "pareto_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def run_soak_test(runs: int = 20, out_path: str = "outputs/pareto/soak_test.json"):
    base_dir = os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    dit_manifest, te_manifest = ensure_arenas(base_dir)
    tok_dir = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/processor")

    te = Qwen3VLStreamingTextEncoder(te_manifest, tok_dir, cache_dir=os.path.join(base_dir, "outputs/prompt_cache"))
    emb, _, _ = te.encode_prompt("A sunlit specialty coffee shop chalkboard menu", use_cache=True)
    del te
    gc.collect()
    torch.cuda.empty_cache()

    dit = QwenImage21DiTEngine(dit_manifest, device="cuda:0", host_ring_slots=4)
    records = []
    _, swap0 = get_rss_swap_mb()
    for r in range(runs):
        _, stats = sample_turbo_taylorseer(
            dit, emb, height=1024, width=1024, seed=2000 + r, sigmas=SAMPLE_SIGMAS_TURBO, skip_steps={3, 5}
        )
        rss, swap = get_rss_swap_mb()
        tel = query_gpu_telemetry()
        rec = {
            "run": r + 1,
            "denoise_s": round(stats["total_denoise_s"], 3),
            "peak_vram_mb": round(stats["peak_vram_mb"], 1),
            "rss_mb": round(rss, 1),
            "swap_delta_mb": round(swap - swap0, 1),
            **tel,
        }
        records.append(rec)
        print(f"[SOAK {r+1:02d}/{runs}] {rec}", flush=True)
    dit.close()

    lats = [x["denoise_s"] for x in records]
    report = {
        "runs": runs,
        "p50_s": round(float(np.percentile(lats, 50)), 3),
        "p95_s": round(float(np.percentile(lats, 95)), 3),
        "p99_s": round(float(np.percentile(lats, 99)), 3),
        "vram_drift_mb": round(records[-1]["peak_vram_mb"] - records[0]["peak_vram_mb"], 1),
        "max_swap_delta_mb": round(max(x["swap_delta_mb"] for x in records), 1),
        "max_temp_c": max(x["temp_c"] for x in records),
        "records": records,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("SOAK REPORT:", json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-file", default="eval/prompts.json")
    ap.add_argument("--ref-dir", default="outputs/baseline_int8_convrot")
    ap.add_argument("--out-root", default="outputs/pareto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--soak", type=int, default=0)
    args = ap.parse_args()

    if args.soak > 0:
        run_soak_test(runs=args.soak, out_path=os.path.join(args.out_root, "soak_test.json"))
    else:
        run_pareto_sweep(args.prompts_file, args.ref_dir, args.out_root, limit=args.limit)


if __name__ == "__main__":
    main()
