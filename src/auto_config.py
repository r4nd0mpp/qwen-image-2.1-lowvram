"""
Hardware Auto-Configuration & Pareto-Backed Presets for Qwen-Image-2.1-Turbo.

Automatically detects GPU VRAM, compute capability, system RAM, and disk space,
then selects a safe, zero-swap runtime configuration and resolution guardrails.
"""

from dataclasses import dataclass, asdict
import os
import shutil
from typing import Dict, List, Optional, Set, Tuple

import torch

from src.dit_engine import SAMPLE_SIGMAS_TURBO


@dataclass
class HardwareProfile:
    gpu_name: str
    sm_major: int
    sm_minor: int
    vram_total_mb: int
    ram_total_gb: float
    ram_available_gb: float
    cpu_threads: int
    disk_free_gb: float


@dataclass
class PresetSpec:
    name: str
    description: str
    width: int
    height: int
    sigmas: List[float]
    skip_steps: Tuple[int, ...]
    est_vram_mb: int


PRESETS: Dict[str, PresetSpec] = {
    "fast": PresetSpec(
        name="fast",
        description="Pareto-optimal 1024x1024 (8-step TaylorSeer skip 2 -> 6 passes, ~28.5s, 0.929 SSIM)",
        width=1024,
        height=1024,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(3, 5),
        est_vram_mb=1850,
    ),
    "turbo": PresetSpec(
        name="turbo",
        description="Ultra-fast 1024x1024 (8-step TaylorSeer skip 3 -> 5 passes, ~25.0s, 100% OCR)",
        width=1024,
        height=1024,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(2, 4, 6),
        est_vram_mb=1850,
    ),
    "quality": PresetSpec(
        name="quality",
        description="Full 8-step Turbo 1024x1024 reference (~35.5s, <1.93 GiB VRAM)",
        width=1024,
        height=1024,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(),
        est_vram_mb=1925,
    ),
    "hd": PresetSpec(
        name="hd",
        description="High-res 1280x1280 8-step Turbo (~46.3s, ~2.43 GiB VRAM, 4 GB ceiling)",
        width=1280,
        height=1280,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(),
        est_vram_mb=2435,
    ),
    "wide": PresetSpec(
        name="wide",
        description="3:2 Widescreen 1536x1024 8-step Turbo (~44.0s, ~2.37 GiB VRAM)",
        width=1536,
        height=1024,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(),
        est_vram_mb=2375,
    ),
    "draft": PresetSpec(
        name="draft",
        description="Low-VRAM 512x512 8-step draft (~1.15 GiB VRAM, 0.58s VAE)",
        width=512,
        height=512,
        sigmas=list(SAMPLE_SIGMAS_TURBO),
        skip_steps=(),
        est_vram_mb=1150,
    ),
}


@dataclass
class RuntimeConfig:
    hardware: HardwareProfile
    tier: str
    preset: str
    width: int
    height: int
    host_ring_slots: int
    vae_tile_sample: int
    vae_stride_sample: int
    max_safe_tokens: int
    skip_steps: List[int]
    use_kv_cache: bool
    use_prompt_cache: bool

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["latent_tokens"] = (self.width // 16) * (self.height // 16)
        return d


def _read_meminfo_gb() -> Tuple[float, float]:
    total_kb = avail_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except OSError:
        pass
    return round(total_kb / (1024 * 1024), 2), round(avail_kb / (1024 * 1024), 2)


def detect_hardware(base_dir: str = ".") -> HardwareProfile:
    ram_total, ram_avail = _read_meminfo_gb()
    disk = shutil.disk_usage(base_dir)
    disk_free_gb = round(disk.free / (1024**3), 1)
    cpu_threads = os.cpu_count() or 4

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        sm_major, sm_minor = props.major, props.minor
        vram_total_mb = int(props.total_memory / (1024**2))
    else:
        gpu_name = "CPU-only"
        sm_major, sm_minor = 0, 0
        vram_total_mb = 0

    return HardwareProfile(
        gpu_name=gpu_name,
        sm_major=sm_major,
        sm_minor=sm_minor,
        vram_total_mb=vram_total_mb,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        cpu_threads=cpu_threads,
        disk_free_gb=disk_free_gb,
    )


def auto_config(
    preset: str = "fast",
    width: Optional[int] = None,
    height: Optional[int] = None,
    base_dir: str = ".",
) -> RuntimeConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS.keys())}")
    hw = detect_hardware(base_dir)
    spec = PRESETS[preset]

    # Select streaming tier based on VRAM & available RAM
    if hw.vram_total_mb >= 12000:
        tier = "resident_vram"
        host_ring_slots = 4
        vae_tile, vae_stride = 1024, 768
        max_safe_tokens = 16384
    elif hw.vram_total_mb >= 6000:
        tier = "2tier_ram" if hw.ram_available_gb >= 12.0 else "3tier_nvme_odirect"
        host_ring_slots = 6 if hw.ram_available_gb >= 12.0 else 4
        vae_tile, vae_stride = 768, 576
        max_safe_tokens = 9216
    else:
        # 4 GB VRAM envelope (e.g., RTX 3050 Laptop 3,790 MiB usable)
        tier = "3tier_nvme_odirect"
        host_ring_slots = 4
        vae_tile, vae_stride = 512, 384
        max_safe_tokens = 6400  # Verified safe up to 1280x1280 / 1536x1024; 1536x1536 (9216) OOMs

    w = width or spec.width
    h = height or spec.height
    if w % 16 != 0 or h % 16 != 0:
        raise ValueError(f"Width ({w}) and height ({h}) must be multiples of 16.")

    tokens = (w // 16) * (h // 16)
    if tokens > max_safe_tokens:
        raise ValueError(
            f"Requested {w}x{h} ({tokens} latent tokens) exceeds safe limit "
            f"({max_safe_tokens} tokens) for {hw.gpu_name} ({hw.vram_total_mb} MiB VRAM). "
            f"Use <= 1280x1280 or 1536x1024 on 4 GB VRAM."
        )

    return RuntimeConfig(
        hardware=hw,
        tier=tier,
        preset=preset,
        width=w,
        height=h,
        host_ring_slots=host_ring_slots,
        vae_tile_sample=vae_tile,
        vae_stride_sample=vae_stride,
        max_safe_tokens=max_safe_tokens,
        skip_steps=list(spec.skip_steps),
        use_kv_cache=True,
        use_prompt_cache=True,
    )
