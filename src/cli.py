"""
Instant-use CLI for Qwen-Image-2.1-Turbo on 4 GB+ VRAM (`qwen21`).

Examples:
  qwen21 info
  qwen21 generate "A sunlit specialty coffee shop chalkboard menu" -o cafe.png
  qwen21 generate "Botanical sticker, isolated transparent background" --preset hd --rgba -o sticker.png
  qwen21 serve --port 7860
"""

import argparse
import ctypes
import gc
import json
import os
import time
from typing import Optional

import torch

from src.auto_config import PRESETS, auto_config
from src.dit_engine import QwenImage21DiTEngine, SAMPLE_SIGMAS_TURBO
from src.generate import ensure_arenas, get_rss_swap_mb
from src.phase4_high_params import sample_cfg
from src.phase4_pareto import sample_turbo_taylorseer
from src.scheduler import build_shifted_sigmas
from src.teacache import sample_turbo_teacache
from src.text_encoder import Qwen3VLStreamingTextEncoder
from src.vae_decoder import QwenImage21VAEDecoder, tensor_to_pil


DEFAULT_ROOT = os.environ.get("QWEN21_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def generate_image(
    prompt: str,
    output_path: str = "output.png",
    preset: str = "quality",
    width: Optional[int] = None,
    height: Optional[int] = None,
    seed: int = 1001,
    rgba: bool = False,
    guidance_scale: float = 1.0,
    negative_prompt: str = "",
    base_dir: str = DEFAULT_ROOT,
    warm_dit: Optional[QwenImage21DiTEngine] = None,
    precision: str = "w4a4",
    init_image_path: Optional[str] = None,
    strength: float = 0.65,
    lora_path: Optional[str] = None,
    lora_strength: float = 1.0,
    steps: Optional[int] = None,
    cfg_rescale: float = 0.7,
    ti2i_vision: bool = True,
    progress_cb=None,
) -> dict:
    cfg = auto_config(preset=preset, width=width, height=height, base_dir=base_dir)
    dit_manifest, te_manifest = ensure_arenas(base_dir)
    arena_candidates = {
        "w4a4": os.path.join(base_dir, "models/arena_dit_svdquant_hybrid/dit_blocks_svdquant_hybrid_manifest.json"),
        "w4a4_full": os.path.join(base_dir, "models/arena_dit_svdquant_w4a4/dit_blocks_svdquant_w4a4_manifest.json"),
        "nf4": os.path.join(base_dir, "models/arena_dit_nf4/dit_blocks_nf4_manifest.json"),
        "gguf_nf4": os.path.join(base_dir, "models/arena_dit_base_nf4/dit_blocks_nf4_manifest.json"),
        "int8": dit_manifest,
    }
    actual_precision = precision
    if precision in arena_candidates and os.path.exists(arena_candidates[precision]):
        dit_manifest = arena_candidates[precision]
    else:
        for fallback_name in ("w4a4", "nf4", "w4a4_full", "gguf_nf4", "int8"):
            cand = arena_candidates[fallback_name]
            if os.path.exists(cand):
                dit_manifest = cand
                actual_precision = fallback_name
                break
    tok_dir = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/processor")
    vae_cfg = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/vae/config.json")
    vae_st = os.path.join(base_dir, "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")

    t_all = time.perf_counter()

    # 1. Streaming Text Encoder (with disk cache)
    if progress_cb is not None:
        progress_cb('Encoding prompt', 0, 1, 'Qwen3-VL' + (' + Vision TI2I' if init_image_path and ti2i_vision else ''))
    te = Qwen3VLStreamingTextEncoder(
        te_manifest, tok_dir, cache_dir=os.path.join(base_dir, "outputs/prompt_cache")
    )
    te_cfg_path = os.path.join(base_dir, "models/qwen-image-2.1-base-configs/text_encoder/config.json")
    used_ti2i_vision = False
    if init_image_path and ti2i_vision and os.path.exists(te_cfg_path):
        from PIL import Image as _PILImage
        ref_pil = _PILImage.open(init_image_path).convert("RGB")
        emb, te_s, cache_hit = te.encode_prompt_ti2i(
            prompt, ref_pil, text_encoder_config_path=te_cfg_path, use_cache=cfg.use_prompt_cache
        )
        used_ti2i_vision = True
    else:
        emb, te_s, cache_hit = te.encode_prompt(prompt, use_cache=cfg.use_prompt_cache)
    uncond_emb = None
    if guidance_scale > 1.0:
        uncond_emb, te_neg_s, _ = te.encode_prompt(negative_prompt, use_cache=cfg.use_prompt_cache)
        te_s += te_neg_s
    del te
    gc.collect()
    torch.cuda.empty_cache()

    # 1b. Optional Tiled RGBA VAE Encode (Image-to-Image / Reference Editing)
    init_latents = None
    vae_enc_s = 0.0
    if init_image_path:
        from PIL import Image as PILImage
        from src.vae_encoder import QwenImage21VAEEncoder, pil_to_vae_tensor

        t_enc = time.perf_counter()
        enc = QwenImage21VAEEncoder(vae_cfg)
        enc.load_safetensors(vae_st)
        enc = enc.to(device="cuda:0", dtype=torch.bfloat16).eval()
        x_in = pil_to_vae_tensor(PILImage.open(init_image_path), cfg.width, cfg.height)
        init_latents = enc.encode_tiled(
            x_in, tile_sample=cfg.vae_tile_sample, stride_sample=cfg.vae_stride_sample, normalize=True
        )
        torch.cuda.synchronize("cuda:0")
        vae_enc_s = time.perf_counter() - t_enc
        del enc, x_in
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Streaming DiT (Hybrid RAM+NVMe, TaylorSeer or full 8-step or True CFG or Img2Img)
    owns_dit = warm_dit is None
    dit = warm_dit or QwenImage21DiTEngine(
        dit_manifest,
        device="cuda:0",
        host_ring_slots=cfg.host_ring_slots,
        ram_cache_blocks=cfg.ram_cache_blocks,
        lora_path=lora_path,
        lora_strength=lora_strength,
    )
    custom_schedule = steps is not None and int(steps) > 0
    active_sigmas = (
        build_shifted_sigmas(int(steps), height=cfg.height, width=cfg.width)
        if custom_schedule
        else (cfg.sigmas or list(SAMPLE_SIGMAS_TURBO))
    )
    if guidance_scale > 1.0 and uncond_emb is not None and init_latents is None:
        latents, stats = sample_cfg(
            dit,
            emb,
            uncond_emb,
            height=cfg.height,
            width=cfg.width,
            seed=seed,
            sigmas=active_sigmas,
            guidance_scale=guidance_scale,
            rescale_phi=cfg_rescale,
            progress_cb=progress_cb,
        )
    elif cfg.teacache_thresh > 0.0 and not custom_schedule:
        latents, stats = sample_turbo_teacache(
            dit,
            emb,
            height=cfg.height,
            width=cfg.width,
            seed=seed,
            sigmas=active_sigmas,
            teacache_thresh=cfg.teacache_thresh,
            warmup_steps=cfg.teacache_warmup,
            max_consec_skips=cfg.teacache_max_consec,
            taylor_damp=cfg.teacache_taylor_damp,
            use_kv_cache=cfg.use_kv_cache,
            init_latents=init_latents,
            strength=strength,
            progress_cb=progress_cb,
        )
    elif init_latents is not None:
        latents, stats = dit.sample_turbo(
            emb.to("cuda:0", dtype=torch.bfloat16),
            height=cfg.height,
            width=cfg.width,
            seed=seed,
            sigmas=active_sigmas,
            use_kv_cache=cfg.use_kv_cache,
            init_latents=init_latents,
            strength=strength,
            progress_cb=progress_cb,
        )
    elif cfg.skip_steps and not custom_schedule:
        latents, stats = sample_turbo_taylorseer(
            dit,
            emb,
            height=cfg.height,
            width=cfg.width,
            seed=seed,
            sigmas=active_sigmas,
            skip_steps=set(cfg.skip_steps),
            progress_cb=progress_cb,
        )
    else:
        latents, stats = dit.sample_turbo(
            emb.to("cuda:0", dtype=torch.bfloat16),
            height=cfg.height,
            width=cfg.width,
            seed=seed,
            sigmas=active_sigmas,
            use_kv_cache=cfg.use_kv_cache,
            progress_cb=progress_cb,
        )
    latents_cpu = latents.cpu()
    del latents
    if owns_dit:
        dit.close()
        del dit
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Tiled RGBA VAE Decoder
    if progress_cb is not None:
        progress_cb('Decoding VAE', 1, 1, f'{cfg.width}x{cfg.height}')
    vae = QwenImage21VAEDecoder(vae_cfg)
    vae.load_safetensors(vae_st)
    vae = vae.to(device="cuda:0", dtype=torch.bfloat16).eval()
    torch.cuda.reset_peak_memory_stats("cuda:0")
    t_vae = time.perf_counter()
    img_t = vae.decode_tiled(
        latents_cpu,
        tile_sample=cfg.vae_tile_sample,
        stride_sample=cfg.vae_stride_sample,
        denormalize=True,
    )
    torch.cuda.synchronize("cuda:0")
    vae_s = time.perf_counter() - t_vae
    vae_vram = torch.cuda.max_memory_allocated("cuda:0") / 1024**2
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    from PIL.PngImagePlugin import PngInfo
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", prompt)
    pnginfo.add_text("seed", str(seed))
    pnginfo.add_text("preset", cfg.preset)
    pnginfo.add_text("precision", actual_precision)
    pnginfo.add_text("guidance_scale", str(guidance_scale))
    tensor_to_pil(img_t, rgba=rgba).save(output_path, pnginfo=pnginfo)
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    rss, swap = get_rss_swap_mb()

    return {
        "output_path": os.path.abspath(output_path),
        "preset": cfg.preset,
        "precision": actual_precision,
        "steps": len(active_sigmas),
        "ti2i_vision": used_ti2i_vision,
        "seed": seed,
        "tier": cfg.tier,
        "ram_cache_blocks": cfg.ram_cache_blocks,
        "resolution": f"{cfg.width}x{cfg.height}",
        "guidance_scale": guidance_scale,
        "rgba": rgba,
        "text_encode_s": round(te_s, 3),
        "text_cache_hit": cache_hit,
        "denoise_s": round(stats["total_denoise_s"], 3),
        "vae_encode_s": round(vae_enc_s, 3),
        "vae_s": round(vae_s, 3),
        "mode": "img2img" if init_image_path else "t2i",
        "lora": os.path.basename(lora_path) if lora_path else None,
        "total_s": round(time.perf_counter() - t_all, 3),
        "dit_peak_vram_mb": round(stats["peak_vram_mb"], 1),
        "vae_peak_vram_mb": round(vae_vram, 1),
        "rss_mb": round(rss, 1),
        "swap_mb": round(swap, 1),
    }


def main():
    ap = argparse.ArgumentParser(prog="qwen21", description="Qwen-Image-2.1-Turbo 4 GB VRAM CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show detected hardware, auto-config, and presets")
    p_info.add_argument("--preset", default="quality", choices=list(PRESETS.keys()))

    p_doc = sub.add_parser("doctor", help="Check GPU (sm_80+), CUDA/Triton versions, and model arenas")
    p_doc.add_argument("--root", default=DEFAULT_ROOT, help="Model/arena workspace root")

    p_setup = sub.add_parser("setup", help="Bootstrap workspace directories and optionally pack/download models")
    p_setup.add_argument("--root", default=DEFAULT_ROOT, help="Model/arena workspace root")
    p_setup.add_argument("--gguf", default=None, help="Path to a Qwen-Image-2.1 .gguf file to pack into NF4 arena")
    p_setup.add_argument("--pack-nf4", action="store_true", help="Pack INT8 ConvRot Turbo safetensors into NF4 arena")
    p_setup.add_argument("--pack-text-encoder", action="store_true", help="Pack Qwen3-VL-8B text encoder arena")
    p_setup.add_argument("--hf-repo", default=None, help="Optional Hugging Face repo ID to download into models/hf_download")
    p_setup.add_argument("--check", action="store_true", help="Only inspect workspace readiness without writing")

    p_gen = sub.add_parser("generate", help="Generate an image with auto-configured streaming")
    p_gen.add_argument("prompt", help="Text prompt")
    p_gen.add_argument("-o", "--output", default="output.png", help="Output PNG path")
    p_gen.add_argument("--preset", default="quality", choices=list(PRESETS.keys()))
    p_gen.add_argument("--width", type=int, default=None)
    p_gen.add_argument("--height", type=int, default=None)
    p_gen.add_argument("--seed", type=int, default=1001)
    p_gen.add_argument("--cfg", type=float, default=1.0, help="True CFG scale (>1.0 doubles passes for stronger prompt adherence)")
    p_gen.add_argument("--neg", default="", help="Negative prompt (used when --cfg > 1.0)")
    p_gen.add_argument("--rgba", action="store_true", help="Save native 4-channel RGBA PNG")
    p_gen.add_argument("--root", default=DEFAULT_ROOT, help="Model/arena workspace root")
    p_gen.add_argument("--precision", default="w4a4", choices=["nf4", "int8", "gguf_nf4"], help="DiT weights (nf4, int8, gguf_nf4)")
    p_gen.add_argument("--init-image", default=None, help="Optional reference image path for Img2Img editing")
    p_gen.add_argument("--strength", type=float, default=0.65, help="Img2Img denoise strength (0.15-1.0)")
    p_gen.add_argument("--lora", default=None, help="Optional .safetensors LoRA adapter path")
    p_gen.add_argument("--lora-strength", type=float, default=1.0, help="LoRA adapter strength")
    p_gen.add_argument("--steps", type=int, default=None, help="Custom shifted FlowMatch step count (e.g. 20-50 for Base schedule)")
    p_gen.add_argument("--cfg-rescale", type=float, default=0.7, help="CFG norm-rescaling phi in [0.0, 1.0] (default: 0.7)")
    p_gen.add_argument("--no-ti2i-vision", action="store_true", help="Disable Qwen3-VL vision encoder during Img2Img")

    p_gguf = sub.add_parser("pack-gguf", help="Pack a Qwen-Image-2.1 .gguf checkpoint into 4K NF4 arena")
    p_gguf.add_argument("gguf_path", help="Path to .gguf file")
    p_gguf.add_argument("--out", default="models/arena_dit_base_nf4", help="Output arena directory")

    p_srv = sub.add_parser("serve", help="Launch minimal local web demo UI (warm daemon)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7860)

    args = ap.parse_args()
    if args.cmd == "info":
        cfg = auto_config(preset=args.preset, base_dir=DEFAULT_ROOT)
        print(json.dumps(cfg.to_dict(), indent=2))
        print("\nAvailable presets:")
        for k, v in PRESETS.items():
            print(f"  {k:8s} | {v.width:4d}x{v.height:<4d} | ~{v.est_vram_mb} MiB VRAM | {v.description}")
    elif args.cmd == "generate":
        res = generate_image(
            prompt=args.prompt,
            output_path=args.output,
            preset=args.preset,
            width=args.width,
            height=args.height,
            seed=args.seed,
            rgba=args.rgba,
            precision=args.precision,
            init_image_path=args.init_image,
            strength=args.strength,
            lora_path=args.lora,
            lora_strength=args.lora_strength,
            guidance_scale=args.cfg,
            negative_prompt=args.neg,
            base_dir=args.root,
            steps=args.steps,
            cfg_rescale=args.cfg_rescale,
            ti2i_vision=not args.no_ti2i_vision,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "pack-gguf":
        from src.gguf_packer import pack_gguf_to_nf4_arena
        man = pack_gguf_to_nf4_arena(args.gguf_path, args.out)
        print(json.dumps({"manifest": man}))
    elif args.cmd == "doctor":
        from src.setup_models import run_doctor
        report = run_doctor(args.root)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
    elif args.cmd == "setup":
        from src.setup_models import run_setup
        res = run_setup(
            base_dir=args.root,
            gguf_path=args.gguf,
            pack_nf4=args.pack_nf4,
            pack_text_encoder=args.pack_text_encoder,
            hf_repo=args.hf_repo,
            check_only=args.check,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "serve":
        from src.web_demo import run_server
        run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
