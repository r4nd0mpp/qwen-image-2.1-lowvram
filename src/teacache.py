"""
Milestone 4 (v0.6.0): Dynamic Residual / Velocity Caching (TeaCache) for Qwen-Image-2.1-Turbo.

Uses the zero-block resident input-modulated hidden state (`h_mod0 = AdaLN(img_in(x_t), t)`)
to measure relative L1 change between denoising steps (~0.3 ms, 0.0 MB NVMe I/O).
When cumulative relative L1 delta stays below `teacache_thresh`, all 32 NVMe-streamed DiT
blocks are skipped and the velocity is predicted via cached velocity reuse (`taylor_damp=0.0`)
or damped 1st-order Taylor extrapolation (`0 < taylor_damp <= 1.0`).
"""

import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.dit_engine import QwenImage21DiTEngine, SAMPLE_SIGMAS_TURBO
from src.fused_ops import fused_adaln_modulate


@torch.inference_mode()
def _compute_modulated_input(
    dit: QwenImage21DiTEngine,
    latents: torch.Tensor,
    sigma_val: float,
) -> torch.Tensor:
    """Compute resident-only AdaLN-modulated input `h_mod0` (~0.3 ms, 0 NVMe blocks)."""
    img_h = F.linear(latents, dit.resident["img_in.weight"])
    t_tensor = torch.tensor([sigma_val], dtype=torch.float32, device=dit.device)
    temb = dit._timestep_embed(t_tensor)
    mod = dit._compute_modulation(temb)
    scale1 = mod.chunk(2, dim=-1)[0].chunk(2, dim=-1)[0][0]
    return fused_adaln_modulate(img_h, scale1, None, None, eps=1e-6)


@torch.inference_mode()
def sample_turbo_teacache(
    dit: QwenImage21DiTEngine,
    encoder_hidden_states: torch.Tensor,
    height: int = 1024,
    width: int = 1024,
    seed: int = 1001,
    sigmas: Optional[List[float]] = None,
    teacache_thresh: float = 0.35,
    warmup_steps: int = 2,
    max_consec_skips: int = 1,
    taylor_damp: float = 0.5,
    use_kv_cache: bool = True,
    init_latents: Optional[torch.Tensor] = None,
    strength: float = 0.7,
    progress_cb=None,
) -> Tuple[torch.Tensor, dict]:
    """
    FlowMatch Euler Turbo sampler with dynamic TeaCache step skipping.

    Always evaluates warmup steps (including step 0 prefix KV extraction) and the final
    step (fine detail / OCR). Supports direct velocity reuse (`taylor_damp=0.0`, default)
    or damped/full 1st-order Taylor velocity extrapolation (`taylor_damp` in `(0, 1]`).
    """
    img_h, img_w = height // 16, width // 16
    M_img = img_h * img_w
    sigmas = list(sigmas or SAMPLE_SIGMAS_TURBO)
    num_steps = len(sigmas)
    is_cuda = dit.device.type == "cuda"

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((1, 1, 64, img_h, img_w), generator=gen, dtype=dit.dtype).to(dit.device)
    noise = noise.view(1, 64, M_img).transpose(1, 2).contiguous()

    start_idx = 0
    if init_latents is not None:
        start_idx = max(0, min(num_steps - 1, int(round((1.0 - strength) * num_steps))))
        s0 = sigmas[start_idx]
        x0 = init_latents.to(device=dit.device, dtype=dit.dtype)
        if x0.ndim == 5:
            x0 = x0.reshape(1, 64, M_img).transpose(1, 2).contiguous()
        latents = (1.0 - s0) * x0 + s0 * noise
    else:
        latents = noise

    emb = encoder_hidden_states.to(device=dit.device, dtype=dit.dtype)
    pre_txt = dit._txt_in(emb)
    kv_cache = [None] * dit.num_layers if use_kv_cache else None

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(dit.device)
    t_total = time.perf_counter()

    prev_hm: Optional[torch.Tensor] = None
    prev_v: Optional[torch.Tensor] = None
    prev_v2: Optional[torch.Tensor] = None
    prev_s: Optional[float] = None
    prev_s2: Optional[float] = None
    accum_delta = 0.0
    consec_skips = 0

    dit_passes = 0
    skipped_steps: List[int] = []
    step_times: List[float] = []

    for i in range(start_idx, num_steps):
        s = sigmas[i]
        t_step = time.perf_counter()
        hm = _compute_modulated_input(dit, latents, s)
        if prev_hm is not None:
            rel_l1 = (hm - prev_hm).abs().mean().item() / (prev_hm.abs().mean().item() + 1e-6)
        else:
            rel_l1 = float("inf")

        is_warmup = (i - start_idx) < warmup_steps
        is_last = i == num_steps - 1
        can_skip = (
            teacache_thresh > 0.0
            and not is_warmup
            and not is_last
            and prev_v is not None
            and consec_skips < max_consec_skips
            and (accum_delta + rel_l1) < teacache_thresh
        )

        if can_skip:
            accum_delta += rel_l1
            consec_skips += 1
            skipped_steps.append(i)
            if taylor_damp > 0.0 and prev_v2 is not None and prev_s is not None and prev_s2 is not None and abs(prev_s - prev_s2) > 1e-6:
                slope = (prev_v - prev_v2) / (prev_s - prev_s2)
                v = prev_v + (taylor_damp * (s - prev_s)) * slope
            else:
                v = prev_v
        else:
            kv_mode = "extract" if (use_kv_cache and dit_passes == 0) else ("cached" if use_kv_cache else None)
            v = dit.forward_step(
                latents,
                pre_txt,
                s,
                img_h,
                img_w,
                kv_cache=kv_cache,
                kv_cache_mode=kv_mode,
                preprojected_txt=pre_txt,
            )
            prev_v2, prev_s2 = prev_v, prev_s
            prev_v, prev_s = v, s
            accum_delta = 0.0
            consec_skips = 0
            dit_passes += 1

        prev_hm = hm
        s_next = sigmas[i + 1] if i + 1 < num_steps else 0.0
        dt = s_next - s
        latents = (latents.float() + dt * v.float()).to(dit.dtype)

        if is_cuda:
            torch.cuda.synchronize(dit.device)
        step_times.append(time.perf_counter() - t_step)
        if progress_cb is not None:
            tag = 'TeaCache skip' if can_skip else f'pass {dit_passes}'
            progress_cb('Denoising', i - start_idx + 1, num_steps - start_idx, tag)

    total_time = time.perf_counter() - t_total
    peak_vram_mib = (torch.cuda.max_memory_allocated(dit.device) / (1024**2)) if is_cuda else 0.0

    out = latents.transpose(1, 2).contiguous().view(1, 64, 1, img_h, img_w)
    stats = {
        "total_denoise_s": total_time,
        "num_steps": num_steps - start_idx,
        "dit_passes": dit_passes,
        "skipped_steps": skipped_steps,
        "step_times_s": step_times,
        "peak_vram_mb": peak_vram_mib,
        "teacache_thresh": teacache_thresh,
        "taylor_damp": taylor_damp,
    }
    return out, stats
