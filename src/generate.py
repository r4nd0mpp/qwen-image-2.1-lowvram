"""
End-to-End Low-VRAM Qwen-Image-2.1-Turbo Inference Pipeline (4 GB RTX 3050 sm_86).

Stages cleanly in sequence to keep Peak VRAM < 2.0 GiB, Peak RSS < 2.5 GiB, Swap = 0 MiB:
  1. Streaming Qwen3-VL-8B INT8 ConvRot Text Encoder (NVMe O_DIRECT + disk embedding cache)
  2. Streaming 32L Qwen-Image-2.1-Turbo INT8 ConvRot DiT (NVMe O_DIRECT + Prefix KV Cache + 8-step Euler)
  3. Tiled RGBA AutoencoderKLQwenImage21 BF16 VAE Decoder -> RGB or RGBA PNG
"""

import argparse
import gc
import json
import os
import time

import torch

from src.dit_engine import QwenImage21DiTEngine, SAMPLE_SIGMAS_TURBO
from src.text_encoder import Qwen3VLStreamingTextEncoder, pack_text_encoder_to_arena
from src.vae_decoder import QwenImage21VAEDecoder, tensor_to_pil


def get_rss_swap_mb():
    rss = swap = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmSwap:"):
                swap = int(line.split()[1]) / 1024.0
    return rss, swap


def ensure_arenas(base_dir: str):
    dit_manifest = os.path.join(base_dir, "models/arena_dit/dit_blocks_manifest.json")
    te_manifest = os.path.join(base_dir, "models/arena_text_encoder/qwen3vl_layers_manifest.json")
    if not os.path.exists(te_manifest):
        te_st = os.path.join(base_dir, "models/quantized/text_encoders/qwen3vl_8b_int8_convrot.safetensors")
        print(f"Packing text encoder arena from {te_st}...", flush=True)
        t0 = time.perf_counter()
        pack_text_encoder_to_arena(te_st, os.path.dirname(te_manifest), num_layers=36)
        print(f"Packed text encoder arena in {time.perf_counter()-t0:.2f}s", flush=True)
    return dit_manifest, te_manifest


def run_prompts(
    prompts_cfg: list,
    out_dir: str,
    base_dir: str = os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))),
    steps: int = 8,
    use_kv_cache: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)
    dit_manifest, te_manifest = ensure_arenas(base_dir)
    tok_dir = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/processor")
    vae_cfg = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/vae/config.json")
    vae_st = os.path.join(base_dir, "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")

    # Stage 1: Encode all prompts (and cache to disk), then free encoder completely
    te = Qwen3VLStreamingTextEncoder(te_manifest, tok_dir, cache_dir=os.path.join(base_dir, "outputs/prompt_cache"))
    encoded = []
    for item in prompts_cfg:
        emb, te_s, hit = te.encode_prompt(item["prompt"], use_cache=True)
        print(f"[TE] {item['id']:30s} | len={emb.shape[1]:3d} | {te_s:.2f}s (cache_hit={hit})", flush=True)
        encoded.append((item, emb, te_s, hit))
    del te
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Denoise all prompts with resident DiT streamer, then free DiT completely
    sigmas = SAMPLE_SIGMAS_TURBO[:steps] if steps == 8 else [1.0 - i / steps for i in range(steps)]
    dit = QwenImage21DiTEngine(dit_manifest, device="cuda:0", host_ring_slots=4)
    latents_list = []
    for item, emb, te_s, hit in encoded:
        lat, stats = dit.sample_turbo(
            emb,
            height=item.get("height", 1024),
            width=item.get("width", 1024),
            seed=item.get("seed", 1001),
            sigmas=sigmas,
            use_kv_cache=use_kv_cache,
        )
        rss, swap = get_rss_swap_mb()
        print(
            f"[DiT] {item['id']:29s} | {stats['total_denoise_s']:.2f}s "
            f"({stats['cached_step_s']:.2f}s/step) | VRAM={stats['peak_vram_mb']:.0f} MiB | RSS={rss:.0f} MiB | Swap={swap:.0f} MiB",
            flush=True,
        )
        latents_list.append((item, lat.cpu(), te_s, hit, stats, rss, swap))
    dit.close()
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: Tiled RGBA VAE decode all latents -> PNGs
    vae = QwenImage21VAEDecoder(vae_cfg)
    vae.load_safetensors(vae_st)
    vae = vae.to(device="cuda:0", dtype=torch.bfloat16).eval()

    records = []
    for item, lat, te_s, hit, stats, rss, swap in latents_list:
        torch.cuda.reset_peak_memory_stats("cuda:0")
        t0 = time.perf_counter()
        img_t = vae.decode_tiled(lat, tile_sample=512, stride_sample=384, denormalize=True)
        torch.cuda.synchronize("cuda:0")
        vae_s = time.perf_counter() - t0
        vae_vram = torch.cuda.max_memory_allocated("cuda:0") / 1024**2
        pil_img = tensor_to_pil(img_t, rgba=bool(item.get("rgba", False)))
        out_path = os.path.join(out_dir, f"{item['id']}.png")
        pil_img.save(out_path)
        print(f"[VAE] {item['id']:29s} | {vae_s:.2f}s | VRAM={vae_vram:.0f} MiB -> {out_path}", flush=True)
        records.append(
            {
                "id": item["id"],
                "category": item.get("category", "custom"),
                "width": item.get("width", 1024),
                "height": item.get("height", 1024),
                "rgba": bool(item.get("rgba", False)),
                "text_encode_s": round(te_s, 3),
                "text_cache_hit": hit,
                "denoise_total_s": round(stats["total_denoise_s"], 3),
                "denoise_step0_s": round(stats["step_times_s"][0], 3),
                "denoise_cached_step_s": round(stats["cached_step_s"], 3),
                "dit_peak_vram_mb": round(stats["peak_vram_mb"], 1),
                "vae_decode_s": round(vae_s, 3),
                "vae_peak_vram_mb": round(vae_vram, 1),
                "rss_mb": round(rss, 1),
                "swap_mb": round(swap, 1),
                "output_png": out_path,
            }
        )

    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nSaved metrics -> {metrics_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-file", type=str, default="eval/prompts.json")
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--id", type=str, default="smoke_test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="outputs/baseline_int8_convrot")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    if args.prompt is not None:
        items = [{"id": args.id, "prompt": args.prompt, "width": args.width, "height": args.height, "seed": args.seed, "rgba": False}]
    else:
        with open(args.prompts_file) as f:
            items = json.load(f)
        if args.limit > 0:
            items = items[: args.limit]
    run_prompts(items, out_dir=args.out_dir, steps=args.steps)


if __name__ == "__main__":
    main()
