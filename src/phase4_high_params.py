"""
Phase 4B: High-Parameter Stress & Quality Ceiling Benchmark (4 GB RTX 3050).

Probes higher-parameter operating points beyond the 8-step 1024x1024 baseline:
  1. High-resolution scaling (8-step Turbo):
       - 1280x1280 (6,400 latent tokens, 1.56x)
       - 1536x1024 (6,144 latent tokens, 3:2 widescreen)
       - 1536x1536 (9,216 latent tokens, 2.25x)
       - 2048x2048 (16,384 latent tokens, 4.00x — 4 GB VRAM ceiling probe)
  2. High step counts (1024x1024):
       - 12step_hq (12-step Turbo-shifted flow schedule)
       - 16step_hq (16-step Turbo-shifted flow schedule)
  3. True Classifier-Free Guidance (CFG=2.5, 8-step, 1024x1024, 16 DiT passes)

Evaluated on two diagnostic prompts:
  - typo_book_cover        (dense typography + OCR recall)
  - rgba_botanical_sticker (native RGBA alpha channel integrity)
"""

import gc
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from src.dit_engine import QwenImage21DiTEngine, SAMPLE_SIGMAS_TURBO
from src.generate import ensure_arenas, get_rss_swap_mb
from src.phase4_pareto import compute_psnr_ssim, check_ocr_recall, query_gpu_telemetry
from src.text_encoder import Qwen3VLStreamingTextEncoder
from src.vae_decoder import QwenImage21VAEDecoder, tensor_to_pil


DIAGNOSTIC_IDS = ["typo_book_cover", "rgba_botanical_sticker"]


def interpolate_sigmas(base_sigmas: List[float], n_steps: int) -> List[float]:
    """Smoothly resample the Turbo sigma curve to n_steps in [1.0 .. >0]."""
    src_x = np.linspace(0.0, 1.0, len(base_sigmas) + 1)
    src_y = np.array(base_sigmas + [0.0], dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, n_steps + 1)[:-1]
    dst_y = np.interp(dst_x, src_x, src_y)
    return [float(v) for v in dst_y]


@torch.no_grad()
def sample_cfg(
    dit: QwenImage21DiTEngine,
    cond_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    height: int = 1024,
    width: int = 1024,
    seed: int = 1001,
    sigmas: List[float] = SAMPLE_SIGMAS_TURBO,
    guidance_scale: float = 2.5,
    rescale_phi: float = 0.7,
    progress_cb=None,
) -> Tuple[torch.Tensor, Dict]:
    img_h, img_w = height // 16, width // 16
    num_tokens = img_h * img_w
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((1, 1, 64, img_h, img_w), generator=gen, dtype=dit.dtype).to(dit.device)
    latents = latents.view(1, 64, num_tokens).transpose(1, 2).contiguous()

    sigmas_with_zero = list(sigmas) + [0.0]
    kv_cond = [None] * dit.num_layers
    kv_uncond = [None] * dit.num_layers
    cond_gpu = cond_emb.to(dit.device, dtype=dit.dtype)
    uncond_gpu = uncond_emb.to(dit.device, dtype=dit.dtype)
    preproj_cond = dit._txt_in(cond_gpu)
    preproj_uncond = dit._txt_in(uncond_gpu)

    torch.cuda.reset_peak_memory_stats(dit.device)
    torch.cuda.synchronize(dit.device)
    t_start = time.perf_counter()
    step_times = []

    for i, sigma in enumerate(sigmas):
        t0 = time.perf_counter()
        kv_mode = "extract" if i == 0 else "cached"
        v_cond = dit.forward_step(
            latents, cond_gpu, sigma, img_h, img_w,
            kv_cache=kv_cond, kv_cache_mode=kv_mode, preprojected_txt=preproj_cond,
        )
        v_uncond = dit.forward_step(
            latents, uncond_gpu, sigma, img_h, img_w,
            kv_cache=kv_uncond, kv_cache_mode=kv_mode, preprojected_txt=preproj_uncond,
        )
        v_guided = v_uncond.float() + guidance_scale * (v_cond.float() - v_uncond.float())
        if rescale_phi > 0.0:
            std_cond = v_cond.float().std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            std_guided = v_guided.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            v_rescaled = v_guided * (std_cond / std_guided)
            v_guided = rescale_phi * v_rescaled + (1.0 - rescale_phi) * v_guided
        dt = sigmas_with_zero[i + 1] - sigma
        latents = (latents.float() + dt * v_guided).to(dit.dtype)
        torch.cuda.synchronize(dit.device)
        step_times.append(time.perf_counter() - t0)
        if progress_cb is not None:
            progress_cb('Denoising (CFG)', i + 1, len(sigmas), f'CFG step {i + 1}/{len(sigmas)}')

    total_s = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(dit.device) / 1024**2
    latents_5d = latents.transpose(1, 2).reshape(1, 64, 1, img_h, img_w).contiguous()
    return latents_5d, {
        "total_denoise_s": total_s,
        "step_times_s": step_times,
        "peak_vram_mb": peak_vram_mb,
        "dit_passes": len(sigmas) * 2,
    }


def rgba_stats(png_path: str) -> Dict[str, float]:
    im = Image.open(png_path)
    arr = np.array(im)
    if arr.ndim == 3 and arr.shape[2] == 4:
        a = arr[:, :, 3]
        return {
            "pct_transparent": round(float((a < 20).mean() * 100.0), 1),
            "pct_opaque": round(float((a > 235).mean() * 100.0), 1),
        }
    return {"pct_transparent": 0.0, "pct_opaque": 100.0}


def run_high_param_suite(
    prompts_file: str = "eval/prompts.json",
    ref_dir: str = "outputs/baseline_int8_convrot",
    out_root: str = "outputs/high_params",
):
    base_dir = os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    dit_manifest, te_manifest = ensure_arenas(base_dir)
    tok_dir = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/processor")
    vae_cfg = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/vae/config.json")
    vae_st = os.path.join(base_dir, "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")

    with open(prompts_file) as f:
        all_prompts = json.load(f)
    prompts = [p for p in all_prompts if p["id"] in DIAGNOSTIC_IDS]

    print("=== Stage 1: Encoding diagnostic + empty negative prompt ===", flush=True)
    te = Qwen3VLStreamingTextEncoder(te_manifest, tok_dir, cache_dir=os.path.join(base_dir, "outputs/prompt_cache"))
    embs = {}
    for p in prompts:
        emb, _, _ = te.encode_prompt(p["prompt"], use_cache=True)
        embs[p["id"]] = emb.cpu()
    uncond_emb, _, _ = te.encode_prompt("", use_cache=True)
    uncond_emb = uncond_emb.cpu()
    del te
    gc.collect()
    torch.cuda.empty_cache()

    configs = [
        {"name": "res_1280x1280_8step", "h": 1280, "w": 1280, "sigmas": SAMPLE_SIGMAS_TURBO, "cfg": 1.0, "pids": DIAGNOSTIC_IDS},
        {"name": "res_1536x1024_8step", "h": 1024, "w": 1536, "sigmas": SAMPLE_SIGMAS_TURBO, "cfg": 1.0, "pids": DIAGNOSTIC_IDS},
        {"name": "res_1536x1536_8step", "h": 1536, "w": 1536, "sigmas": SAMPLE_SIGMAS_TURBO, "cfg": 1.0, "pids": DIAGNOSTIC_IDS},
        {"name": "res_2048x2048_8step", "h": 2048, "w": 2048, "sigmas": SAMPLE_SIGMAS_TURBO, "cfg": 1.0, "pids": ["typo_book_cover"]},
        {"name": "steps_12_1024",       "h": 1024, "w": 1024, "sigmas": interpolate_sigmas(SAMPLE_SIGMAS_TURBO, 12), "cfg": 1.0, "pids": DIAGNOSTIC_IDS},
        {"name": "steps_16_1024",       "h": 1024, "w": 1024, "sigmas": interpolate_sigmas(SAMPLE_SIGMAS_TURBO, 16), "cfg": 1.0, "pids": DIAGNOSTIC_IDS},
        {"name": "cfg_2.5_8step_1024",  "h": 1024, "w": 1024, "sigmas": SAMPLE_SIGMAS_TURBO, "cfg": 2.5, "pids": DIAGNOSTIC_IDS},
    ]

    print("=== Stage 2: DiT High-Parameter Sweep ===", flush=True)
    dit = QwenImage21DiTEngine(dit_manifest, device="cuda:0", host_ring_slots=4)
    _ = dit.forward_step(
        torch.randn(1, 4096, 64, device="cuda:0", dtype=torch.bfloat16),
        embs[DIAGNOSTIC_IDS[0]].to("cuda:0", dtype=torch.bfloat16),
        1.0, 64, 64, kv_cache=[None] * 32, kv_cache_mode="extract",
    )
    torch.cuda.synchronize()

    latents_store = {}
    raw_results = []

    for cfg in configs:
        cname = cfg["name"]
        h, w = cfg["h"], cfg["w"]
        tokens = (h // 16) * (w // 16)
        for p in prompts:
            if p["id"] not in cfg["pids"]:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            try:
                if cfg["cfg"] > 1.0:
                    lat, st = sample_cfg(
                        dit,
                        embs[p["id"]],
                        uncond_emb,
                        height=h,
                        width=w,
                        seed=p["seed"],
                        sigmas=cfg["sigmas"],
                        guidance_scale=cfg["cfg"],
                    )
                else:
                    lat, st = dit.sample_turbo(
                        embs[p["id"]].to("cuda:0", dtype=torch.bfloat16),
                        height=h,
                        width=w,
                        seed=p["seed"],
                        sigmas=cfg["sigmas"],
                        use_kv_cache=True,
                    )
                    st["dit_passes"] = len(cfg["sigmas"])
                rss, swap = get_rss_swap_mb()
                tel = query_gpu_telemetry()
                latents_store[(cname, p["id"])] = lat.cpu()
                rec = {
                    "config": cname,
                    "prompt_id": p["id"],
                    "status": "ok",
                    "height": h,
                    "width": w,
                    "latent_tokens": tokens,
                    "dit_passes": st["dit_passes"],
                    "cfg": cfg["cfg"],
                    "denoise_s": round(st["total_denoise_s"], 3),
                    "s_per_pass": round(st["total_denoise_s"] / st["dit_passes"], 3),
                    "dit_peak_vram_mb": round(st["peak_vram_mb"], 1),
                    "rss_mb": round(rss, 1),
                    "swap_mb": round(swap, 1),
                    **tel,
                }
                print(
                    f"[{cname:20s}] {p['id']:22s} | {rec['denoise_s']:6.2f}s ({rec['s_per_pass']:.2f}s/pass) | "
                    f"VRAM={rec['dit_peak_vram_mb']:.1f} MiB | RSS={rec['rss_mb']:.0f} MiB | swap={rec['swap_mb']:.1f}",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                rec = {
                    "config": cname,
                    "prompt_id": p["id"],
                    "status": "oom",
                    "height": h,
                    "width": w,
                    "latent_tokens": tokens,
                    "error": str(e)[:200],
                }
                print(f"[{cname:20s}] {p['id']:22s} | CUDA OOM at {w}x{h} ({tokens} tokens)", flush=True)
            raw_results.append(rec)

    dit.close()
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    print("=== Stage 3: Tiled RGBA VAE Decode & Scoring ===", flush=True)
    vae = QwenImage21VAEDecoder(vae_cfg)
    vae.load_safetensors(vae_st)
    vae = vae.to(device="cuda:0", dtype=torch.bfloat16).eval()

    for rec in raw_results:
        if rec["status"] != "ok":
            continue
        cname = rec["config"]
        pid = rec["prompt_id"]
        lat = latents_store[(cname, pid)]
        out_dir = os.path.join(out_root, cname)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{pid}.png")

        try:
            torch.cuda.reset_peak_memory_stats("cuda:0")
            t0 = time.perf_counter()
            img_t = vae.decode_tiled(lat, tile_sample=512, stride_sample=384, denormalize=True)
            torch.cuda.synchronize("cuda:0")
            vae_s = time.perf_counter() - t0
            vae_vram = torch.cuda.max_memory_allocated("cuda:0") / 1024**2
            pil_im = tensor_to_pil(img_t, rgba=(pid.startswith("rgba_")))
            pil_im.save(out_path)
            rec["vae_s"] = round(vae_s, 3)
            rec["total_s"] = round(rec["denoise_s"] + vae_s, 3)
            rec["vae_peak_vram_mb"] = round(vae_vram, 1)
            rec["peak_vram_mb"] = round(max(rec["dit_peak_vram_mb"], vae_vram), 1)
            rec["output_path"] = out_path

            ref_path = os.path.join(ref_dir, f"{pid}.png")
            if os.path.exists(ref_path):
                psnr, ssim = compute_psnr_ssim(ref_path, out_path)
                rec["psnr_db"] = round(psnr, 2)
                rec["ssim"] = round(ssim, 4)
            ocr = check_ocr_recall(out_path, pid)
            if ocr is not None:
                rec["ocr_recall"] = round(ocr, 3)
            if pid == "rgba_botanical_sticker":
                rec["rgba"] = rgba_stats(out_path)
            print(
                f"[DECODE {cname:20s}] {pid:22s} | VAE={vae_s:.2f}s (VRAM={vae_vram:.0f} MiB) | "
                f"PSNR={rec.get('psnr_db')} SSIM={rec.get('ssim')} OCR={rec.get('ocr_recall')} RGBA={rec.get('rgba')}",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            rec["vae_status"] = "oom"
            rec["vae_error"] = str(e)[:200]
            print(f"[DECODE {cname:20s}] {pid:22s} | VAE OOM", flush=True)

    del vae
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(out_root, exist_ok=True)
    summary_path = os.path.join(out_root, "high_params_summary.json")
    with open(summary_path, "w") as f:
        json.dump(raw_results, f, indent=2)
    print(f"Saved high-parameter results to {summary_path}", flush=True)


if __name__ == "__main__":
    run_high_param_suite()
