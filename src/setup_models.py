"""
Preflight diagnostics (`qwen21 doctor`) and workspace bootstrap (`qwen21 setup`)
for public installations of qwen-image-21-lowvram.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any, Dict, Optional

import torch


def default_root() -> str:
    return os.environ.get(
        "QWEN21_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
    )


def _disk_free_gb(path: str) -> float:
    target = path if os.path.exists(path) else os.path.dirname(os.path.abspath(path))
    return round(shutil.disk_usage(target).free / (1024 ** 3), 2)


def _ram_gb() -> Dict[str, float]:
    info: Dict[str, float] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["total_gb"] = round(int(line.split()[1]) / (1024 ** 2), 2)
                elif line.startswith("MemAvailable:"):
                    info["available_gb"] = round(int(line.split()[1]) / (1024 ** 2), 2)
    except OSError:
        pass
    return info


def run_doctor(base_dir: Optional[str] = None) -> Dict[str, Any]:
    """Inspect Python, PyTorch/CUDA, Triton, GPU architecture, RAM, disk, and model arenas."""
    root = os.path.abspath(base_dir or default_root())
    errors = []
    warnings = []

    py_ver = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info < (3, 11):
        warnings.append(f"Python {py_ver} detected; Python 3.11+ is recommended for latest PyTorch CUDA 13.x wheels.")

    cuda_avail = torch.cuda.is_available()
    gpu_info: Dict[str, Any] = {"available": cuda_avail}
    if cuda_avail:
        cc = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": torch.cuda.get_device_name(0),
                "compute_capability": f"{cc[0]}.{cc[1]}",
                "vram_mb": int(props.total_memory // (1024 ** 2)),
            }
        )
        if cc[0] < 8:
            errors.append(
                f"GPU {gpu_info['name']} (sm_{cc[0]}{cc[1]}) is below Ampere (sm_80). "
                "INT8 tensor cores (`torch._int_mm`) require NVIDIA Ampere+ (RTX 30xx / 40xx / 50xx)."
            )
    else:
        errors.append("CUDA is not available in PyTorch. Reinstall PyTorch with a CUDA wheel (see install.sh).")

    try:
        import triton
        triton_ver = triton.__version__
    except Exception as e:
        triton_ver = None
        errors.append(f"Triton import failed: {e}")

    models = {
        "dit_nf4_arena": os.path.exists(os.path.join(root, "models/arena_dit_nf4/dit_blocks_nf4_manifest.json")),
        "dit_gguf_nf4_arena": os.path.exists(os.path.join(root, "models/arena_dit_base_nf4/dit_blocks_nf4_manifest.json")),
        "dit_int8_arena": os.path.exists(os.path.join(root, "models/arena_dit/dit_blocks_manifest.json")),
        "text_encoder_arena": os.path.exists(os.path.join(root, "models/arena_text_encoder/qwen3vl_layers_manifest.json")),
        "vae_bf16": os.path.exists(os.path.join(root, "models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors")),
        "tokenizer_configs": os.path.exists(os.path.join(root, "models/qwen-image-2.1-base-configs/processor")),
    }

    if not any([models["dit_nf4_arena"], models["dit_gguf_nf4_arena"], models["dit_int8_arena"]]):
        warnings.append("No packed DiT arena found. Run `qwen21 setup` or `qwen21 pack-gguf <file.gguf>` first.")
    if not models["text_encoder_arena"]:
        warnings.append("Text encoder arena missing (`models/arena_text_encoder/`). Run `qwen21 setup --pack-text-encoder`.")
    if not models["vae_bf16"]:
        warnings.append("VAE weights missing (`models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors`).")

    disk_gb = _disk_free_gb(root)
    if disk_gb < 15.0:
        warnings.append(f"Low free disk space ({disk_gb} GiB); at least 15–20 GiB recommended for arenas.")

    return {
        "ok": len(errors) == 0,
        "root": root,
        "python": py_ver,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton_ver,
        "gpu": gpu_info,
        "ram": _ram_gb(),
        "disk_free_gb": disk_gb,
        "models": models,
        "errors": errors,
        "warnings": warnings,
    }


def run_setup(
    base_dir: Optional[str] = None,
    gguf_path: Optional[str] = None,
    pack_nf4: bool = False,
    pack_text_encoder: bool = False,
    hf_repo: Optional[str] = None,
    check_only: bool = False,
) -> Dict[str, Any]:
    """Create standard workspace directories and optionally download or pack model arenas."""
    root = os.path.abspath(base_dir or default_root())
    dirs = [
        "models/quantized/text_encoders",
        "models/quantized/vae",
        "models/loras",
        "outputs/web_demo",
        "outputs/prompt_cache",
    ]
    created = []
    if not check_only:
        for rel in dirs:
            p = os.path.join(root, rel)
            if not os.path.exists(p):
                os.makedirs(p, exist_ok=True)
                created.append(rel)

    actions = []
    if not check_only and hf_repo:
        from huggingface_hub import snapshot_download
        dest = os.path.join(root, "models/hf_download")
        snapshot_download(repo_id=hf_repo, local_dir=dest)
        actions.append({"action": "hf_download", "repo": hf_repo, "dest": dest})

    if not check_only and gguf_path:
        from src.gguf_packer import pack_gguf_to_nf4_arena
        out_dir = os.path.join(root, "models/arena_dit_base_nf4")
        manifest = pack_gguf_to_nf4_arena(gguf_path, out_dir)
        actions.append({"action": "pack_gguf", "manifest": manifest})

    if not check_only and pack_nf4:
        st_path = os.path.join(root, "models/quantized/qwen-image-2.1-turbo-int8_convrot.safetensors")
        if not os.path.exists(st_path):
            raise FileNotFoundError(f"Source INT8 ConvRot safetensors not found: {st_path}")
        from src.nf4_arena import pack_dit_to_nf4_arena
        out_dir = os.path.join(root, "models/arena_dit_nf4")
        manifest = pack_dit_to_nf4_arena(st_path, out_dir)
        actions.append({"action": "pack_nf4", "manifest": manifest})

    if not check_only and pack_text_encoder:
        from src.generate import ensure_arenas
        _, te_manifest = ensure_arenas(root)
        actions.append({"action": "pack_text_encoder", "manifest": te_manifest})

    report = run_doctor(root)
    return {
        "root": root,
        "check_only": check_only,
        "created_dirs": created,
        "actions": actions,
        "doctor": report,
    }
