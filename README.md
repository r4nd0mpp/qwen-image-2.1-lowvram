# Qwen-Image-2.1-Turbo — 4 GB VRAM Inference Engine (`qwen21`)

Runs **Qwen-Image-2.1-Turbo** (6.8 GiB INT8 ConvRot DiT + 8.8 GiB `Qwen3-VL-8B` + 645 MiB RGBA VAE) natively on a **4 GB VRAM laptop GPU** (NVIDIA RTX 3050 `sm_86`) with **`< 1.93 GiB` VRAM** and **`0.0 MiB` swap**.

## Quick Start

```bash
pip install -e . --no-build-isolation --no-deps

# Inspect auto-detected hardware tier & presets
qwen21 info

# Generate a 1024x1024 image (Pareto-optimal TaylorSeer, ~28.5s)
qwen21 generate "A sunlit specialty coffee shop chalkboard menu" -o cafe.png

# Generate a native transparent RGBA sticker at 1280x1280
qwen21 generate "Botanical eucalyptus wreath sticker, isolated transparent background" \
  --preset hd --rgba -o sticker.png
# Launch the local web testing UI (http://127.0.0.1:7860)
qwen21 serve --port 7860
```

## Presets (Measured on RTX 3050 4 GB, `0.0 MiB` Swap)

| Preset | Resolution | Passes | Total Time | Peak VRAM | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fast` *(default)* | 1024×1024 | 6 (TaylorSeer) | **28.5 s** | 1,850 MiB | Best speed/quality (`0.929` SSIM) |
| `turbo` | 1024×1024 | 5 (TaylorSeer) | **25.0 s** | 1,850 MiB | Fastest 1024² (`100%` OCR) |
| `quality` | 1024×1024 | 8 (Turbo) | 35.5 s | 1,923 MiB | Full 8-step reference |
| `hd` | 1280×1280 | 8 (Turbo) | 46.3 s | 2,427 MiB | Max square res on 4 GB VRAM |
| `wide` | 1536×1024 | 8 (Turbo) | 44.0 s | 2,368 MiB | 3:2 widescreen on 4 GB VRAM |
| `draft` | 512×512 | 8 (Turbo) | 32.6 s | 1,150 MiB | Ultra-low VRAM (`0.58 s` VAE) |

## Research Reports
- `RESEARCH_PIPELINE.md` — End-to-end roadmap & hardware envelope
- `docs/PHASE1_ANATOMY.md` — Model quantization anatomy (`int8_tensorwise` + ConvRot-256) & 3-tier memory budget
- `docs/PHASE4_PARETO_REPORT.md` — Full 10-prompt baseline, Pareto sweep, high-parameter ceiling, and 20-run soak test
