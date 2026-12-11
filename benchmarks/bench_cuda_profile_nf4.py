"""
Phase 10 CUDA 13.4 / Triton 3.9 Profiler for Qwen-Image-2.1 NF4 Engine.
Measures:
  1. Per-step wall time & peak VRAM with ram_cache_blocks=0 (NVMe O_DIRECT) vs ram_cache_blocks=32 (pinned/RAM).
  2. Exact CUDA kernel breakdown via torch.profiler (top kernels, counts, GPU time, CPU time, H2D memcpy time).
  3. Per-linear-layer microbenchmark of unfused NF4 unpack + torch._int_mm vs pure torch._int_mm.
"""

import json
import os
import time
import torch
import triton
from torch.profiler import profile, ProfilerActivity

from src.dit_engine import QwenImage21DiTEngine


def run_step_bench(manifest: str, ram_cache_blocks: int, profile_kernels: bool = False):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    engine = QwenImage21DiTEngine(
        manifest,
        device="cuda:0",
        host_ring_slots=4,
        ram_cache_blocks=ram_cache_blocks,
    )
    img_h, img_w = 64, 64  # 1024x1024
    latents = torch.randn(1, img_h * img_w, 64, device="cuda:0", dtype=torch.bfloat16)
    enc = torch.randn(1, 64, 4096, device="cuda:0", dtype=torch.bfloat16) * 0.5

    # Warmup 1 step (JIT + populate RAM cache if enabled)
    with torch.no_grad():
        _ = engine.forward_step(latents, enc, 0.85, img_h, img_w)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Timed clean step
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = engine.forward_step(latents, enc, 0.70, img_h, img_w)
    torch.cuda.synchronize()
    step_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    kernel_summary = None
    if profile_kernels:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            with torch.no_grad():
                _ = engine.forward_step(latents, enc, 0.55, img_h, img_w)
            torch.cuda.synchronize()

        avgs = prof.key_averages()
        total_cuda_us = sum(e.self_device_time_total for e in avgs)
        total_cpu_us = sum(e.self_cpu_time_total for e in avgs)
        rows = sorted(avgs, key=lambda e: e.self_device_time_total, reverse=True)[:25]
        top_ops = []
        for e in rows:
            if e.self_device_time_total <= 0:
                continue
            top_ops.append(
                {
                    "name": e.key[:90],
                    "calls": int(e.count),
                    "cuda_ms": round(e.self_device_time_total / 1000.0, 2),
                    "cuda_pct": round(100.0 * e.self_device_time_total / max(total_cuda_us, 1.0), 2),
                    "cpu_ms": round(e.self_cpu_time_total / 1000.0, 2),
                }
            )

        # Bucket by category
        buckets = {
            "int8_gemm": 0.0,
            "nf4_unpack": 0.0,
            "convrot_hadamard_quant": 0.0,
            "attention_sdpa": 0.0,
            "fused_adaln_swiglu_rope": 0.0,
            "memcpy_h2d_d2d": 0.0,
            "other_cuda": 0.0,
        }
        for e in avgs:
            ms = e.self_device_time_total / 1000.0
            if ms <= 0:
                continue
            k = e.key.lower()
            if "memcpy" in k or "copy_" in k:
                buckets["memcpy_h2d_d2d"] += ms
            elif "nf4" in k or "unpack" in k:
                buckets["nf4_unpack"] += ms
            elif "int_mm" in k or "i8816" in k or "imma" in k or "gemm" in k or "cutlass" in k or "cublas" in k or "nvjet" in k:
                buckets["int8_gemm"] += ms
            elif "hadamard" in k or "convrot" in k or "quant" in k or "dequant" in k or "epilogue" in k:
                buckets["convrot_hadamard_quant"] += ms
            elif "flash" in k or "sdpa" in k or "attention" in k or "fmha" in k:
                buckets["attention_sdpa"] += ms
            elif "adaln" in k or "swiglu" in k or "rms" in k or "rotary" in k or "residual" in k:
                buckets["fused_adaln_swiglu_rope"] += ms
            else:
                buckets["other_cuda"] += ms

        kernel_summary = {
            "total_cuda_ms": round(total_cuda_us / 1000.0, 2),
            "total_cpu_ms": round(total_cpu_us / 1000.0, 2),
            "buckets_ms": {k: round(v, 2) for k, v in buckets.items()},
            "top_ops": top_ops[:15],
        }

    del engine
    torch.cuda.empty_cache()
    return {
        "ram_cache_blocks": ram_cache_blocks,
        "step_s": round(step_s, 3),
        "ms_per_block": round(step_s * 1000.0 / 32.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "kernels": kernel_summary,
    }


def main():
    manifest = "models/arena_dit_nf4/dit_blocks_nf4_manifest.json"
    print("Running NVMe-streamed profile (ram_cache_blocks=0)...")
    r_nvme = run_step_bench(manifest, ram_cache_blocks=0, profile_kernels=True)
    print(f"  NVMe step: {r_nvme['step_s']}s ({r_nvme['ms_per_block']} ms/blk), VRAM={r_nvme['peak_vram_mb']} MiB")

    print("Running RAM-cached profile (ram_cache_blocks=32)...")
    r_ram = run_step_bench(manifest, ram_cache_blocks=32, profile_kernels=False)
    print(f"  RAM  step: {r_ram['step_s']}s ({r_ram['ms_per_block']} ms/blk), VRAM={r_ram['peak_vram_mb']} MiB")

    out = {
        "env": {
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "cc": list(torch.cuda.get_device_capability(0)),
        },
        "nvme_streamed": r_nvme,
        "ram_cached": r_ram,
    }
    os.makedirs("outputs/cuda_research", exist_ok=True)
    out_path = "outputs/cuda_research/phase10_cu134_profile.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== KERNEL BUCKETS (ms per 32-block step) ===")
    for k, v in r_nvme["kernels"]["buckets_ms"].items():
        print(f"  {k:26s}: {v:8.2f} ms")
    print(f"  {'TOTAL CUDA TIME':26s}: {r_nvme['kernels']['total_cuda_ms']:8.2f} ms")
    print("\n=== TOP 12 CUDA OPS ===")
    for op in r_nvme["kernels"]["top_ops"][:12]:
        print(f"  {op['cuda_ms']:7.2f} ms ({op['cuda_pct']:5.1f}%) | calls={op['calls']:4d} | {op['name']}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
