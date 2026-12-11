# Qwen-Image-2.1 Low-VRAM Engine (`qwen21`)

Run the full **16.22-billion-parameter** Qwen-Image-2.1 pipeline (**7.12B DiT + 8.77B Qwen3-VL text encoder + 0.34B RGBA VAE**, ~32.4 GiB in BF16) inside **`< 1.5 GiB` peak VRAM** with **`0.0 MiB` swap** on a **4 GB NVIDIA RTX 3050 Laptop GPU**.

## Highlights

- **ConvRot-256 INT8 & Group-128 NF4 Triton Kernels (`sm_80+`):** Custom fused Hadamard ConvRot-256 + `torch._int_mm` INT8 tensor-core engine and `0.58 ms` Triton NF4→INT8 unpack kernel (`3.35 GiB` DiT arena, `0.92–0.93` SSIM vs INT8, `100%` OCR).
- **3-Tier NVMe `O_DIRECT` Block Streamer:** Streams 32 DiT blocks and 36 Qwen3-VL layers with pinned double-buffered host rings, keeping peak VRAM under `1.5–1.9 GiB` and `0.0 MiB` swap on 16 GB laptops.
- **Native GGUF → NF4 Packer (`qwen21 pack-gguf`):** Pure-PyTorch GGUF v3 parser (`Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`) that packs a `4.3 GiB` `Q4_K_M` GGUF checkpoint into a `3.35 GiB` ConvRot-256 NF4 arena in ~14 s.
- **Native 4-Channel RGBA + Img2Img + Runtime LoRA:**
  - Exact tiled RGBA VAE encoder (`42.47 dB` PSNR / `0.9939` SSIM round-trip) and FlowMatch Image-to-Image.
  - Generic runtime LoRA loader (`diffusers` and Kohya/ComfyUI `.safetensors` in `models/loras/`, zero arena repacking, `< 150 MiB` VRAM).
  - Token-chunked SwiGLU MLP unlocking `1536 × 1536` and `2048 × 2048` on 4 GB VRAM.
- **CLI & Local Web Studio:** One-command CLI (`qwen21`) and FastAPI Web UI (`qwen21 serve`) with per-request model unloading + `malloc_trim(0)` for lean idle RAM.

## Hardware & Software Requirements

- **GPU:** NVIDIA Ampere or newer (`sm_80+`: RTX 30xx, 40xx, 50xx) with **4 GB+ VRAM** (required for `torch._int_mm` INT8 tensor cores)
- **OS:** Linux `x86_64` (tested on Arch/Ubuntu with NVMe SSD)
- **RAM:** 16 GB+ system RAM (zero swap enforced by default on `<= 16 GiB` hosts)
- **Python / CUDA:** Python `3.11+`, PyTorch `2.15+` with **CUDA 13.4 (`cu134`)** and **Triton `3.9+`**

## Quick Install

```bash
git clone https://github.com/r4nd0mpp/qwen-image-2.1-lowvram.git qwen-image-2.1-lowvram
cd qwen-image-2.1-lowvram
./install.sh
```

Or install manually into an existing Python 3.11+ environment with CUDA PyTorch already installed:

```bash
pip install --no-build-isolation -e .
qwen21 doctor
```

## Model Setup

Bootstrap the workspace folders and inspect readiness:

```bash
qwen21 setup --check
qwen21 setup
```

Place your quantized weights in `models/` (or pass `--root /path/to/workspace` / `QWEN21_ROOT`):
- **Turbo NF4 arena:** `qwen21 setup --pack-nf4` (from `models/quantized/qwen-image-2.1-turbo-int8_convrot.safetensors`)
- **GGUF checkpoint:** `qwen21 pack-gguf /path/to/qwen-image-2.1-Q4_K_M.gguf --out models/arena_dit_base_nf4`
- **Text encoder arena:** `qwen21 setup --pack-text-encoder` (from `models/quantized/text_encoders/qwen3vl_8b_int8_convrot.safetensors`)
- **VAE weights:** `models/quantized/vae/qwen_image_2.1_vae_bf16.safetensors`
- **Optional LoRAs:** drop `.safetensors` adapters into `models/loras/`

## Usage

### CLI

```bash
# Hardware & model preflight check
qwen21 doctor
qwen21 info

# Text-to-Image (1024x1024, NF4 fast preset ~18-21s)
qwen21 generate "Minimalist Swiss modernist book cover reading 'ARCHITECTURAL ACOUSTICS'" \
  --preset fast --precision nf4 -o poster.png

# Native transparent RGBA PNG
qwen21 generate "Botanical fern sticker, isolated transparent background" \
  --preset fast --precision nf4 --rgba -o sticker.png

# GGUF NF4 checkpoint
qwen21 generate "Editorial portrait in soft window light, 85mm lens" \
  --preset quality --precision gguf_nf4 -o portrait.png

# Image-to-Image (FlowMatch + tiled RGBA VAE encoder)
qwen21 generate "Same composition in watercolor illustration style" \
  --preset fast --precision nf4 --init-image poster.png --strength 0.6 -o edited.png

# With a runtime LoRA adapter
qwen21 generate "Cyberpunk neon street scene" \
  --preset fast --precision nf4 --lora models/loras/my_style.safetensors --lora-strength 0.8 -o neon.png
```

### Local Web Studio

```bash
qwen21 serve --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860` in your browser. Models unload automatically after every request so idle VRAM stays around `~70 MiB`.

## Verified Benchmarks (`RTX 3050 Laptop 4 GB`, `14.88 GiB` RAM, `0.0 MiB` Swap)

| Mode | Resolution | Passes | Denoise | VAE | Peak DiT VRAM | Swap |
|---|---|---:|---:|---:|---:|---:|
| **INT8 (`quality`)** | `1024 × 1024` | 8 | `32.0 s` | `3.6 s` | `1,923 MiB` | `0.0 MiB` |
| **NF4 (`quality`)** | `1024 × 1024` | 8 | `23.1 s` | `3.7 s` | `1,493 MiB` | `0.0 MiB` |
| **NF4 (`fast`)** | `1024 × 1024` | 6 | `16.5 s` | `3.7–4.0 s` | `1,326 MiB` | `0.0 MiB` |
| **GGUF `Q4_K_M` → NF4** | `1024 × 1024` | 8 | `24.3 s` | `3.7 s` | `1,558 MiB` | `0.0 MiB` |
| **Img2Img (`strength=0.6`)** | `1024 × 1024` | 5 | `15.2 s` | `1.8 s` enc + `3.5 s` dec | `1,540 MiB` | `0.0 MiB` |

## Testing

```bash
pytest -q
```

## Roadmap & Research Reports

- [ROADMAP.md](ROADMAP.md) — Full CUDA 13.4 / Triton 3.9 kernel & capability roadmap (`v0.2.2` → `v1.0.0`)
- [docs/PHASE10_CUDA13_KERNEL_RESEARCH.md](docs/PHASE10_CUDA13_KERNEL_RESEARCH.md) — CUDA 13.4 profiler roofline & fused Triton kernel benchmarks
- [docs/PHASE7_QUALITY_AND_SPEED_REPORT.md](docs/PHASE7_QUALITY_AND_SPEED_REPORT.md) — NF4, GGUF, Img2Img & LoRA evaluation

## License

Apache-2.0 — see [LICENSE](LICENSE).
