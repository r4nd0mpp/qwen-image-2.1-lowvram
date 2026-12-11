# Qwen-Image-2.1 Low-VRAM Engine (`qwen21`)

Run the full **16.22-billion-parameter** Qwen-Image-2.1 pipeline (**7.12B DiT + 8.77B Qwen3-VL text encoder + 0.34B RGBA VAE**, ~32.4 GiB in BF16) inside **`~1.1 GiB` peak DiT VRAM** with **`0.0 MiB` swap** on a **4 GB NVIDIA RTX 3050 Laptop GPU** (`15.1–16.0 s` 6-pass `1024 × 1024` denoise).

## Generated Samples (`1024 × 1024` on 4 GB RTX 3050, `v0.3.0` NF4 `fast`, `~1.1 GiB` VRAM)

| Dense Typography (`16.0 s`, `1,136 MiB` VRAM) | Native 4-Ch RGBA (`15.1 s`, `1,116 MiB` VRAM) | Photorealistic 35mm (`~15.5 s`, `~1.1 GiB` VRAM) |
| :---: | :---: | :---: |
| ![Typography Sample](docs/assets/sample_typography.jpg) | ![Native RGBA Sticker Sample](docs/assets/sample_rgba_sticker.png) | ![Photorealistic Night Alley Sample](docs/assets/sample_photoreal.jpg) |

## Highlights

- **Custom CUDA 13.4 / Triton 3.9 Kernels (`sm_80+`):**
  - **SageAttention-Style INT8-QK FlashAttention** (`src/sage_attention.py`, `1.52×` faster attention: `635 ms → 418 ms/step`, `SSIM = 0.9885` vs BF16 FlashAttention-2).
  - **Native `sm_86` `W4A4` INT4 Tensor Cores + Rank-32 SVDQuant** (`src/w4a4_kernel.py`, `src/svdquant_arena.py`, NVRTC `mma.sync.aligned.m16n8k64.s4` hitting **`81.8 TOPS`** with zero `nvcc` install; Hybrid `SSIM = 0.9675`, `1.97 s/step` RAM / `2.12 s/step` NVMe, Full `962–990 MiB` sub-1 GiB VRAM / `1.80 s/step` RAM).
  - **Hybrid Fused INT8 GEMM + BF16 Epilogue** (`_fused_int8_gemm_bf16_kernel`, bit-exact `max_diff = 0.0`, eliminates the `204 MiB` INT32 MLP scratch buffer).
  - **Fused QK-Norm + 3D RoPE + BHSD Transpose** (`7.94×` speedup, `389 ms → 49 ms/step`, `cos = 0.999996`).
  - **Fused SwiGLU + Hadamard-256 ConvRot** (`1.51×` speedup, bit-exact `cos = 1.000000`, `-196 MiB` VRAM).
  - **Group-128 NF4 ConvRot-256** (`0.58 ms` Triton NF4→INT8 unpack, `3.35 GiB` DiT arena, -49% NVMe I/O).
- **3-Tier NVMe `O_DIRECT` Block Streamer:** Streams 32 DiT blocks and 36 Qwen3-VL layers with pinned double-buffered host rings, overlapping **96% of NVMe reads** behind GPU compute (`2.498 s` NVMe vs. `2.391 s` 100% RAM-cached) at `0.0 MiB` swap.
- **Native GGUF → NF4 Packer (`qwen21 pack-gguf`):** Pure-PyTorch GGUF v3 parser (`Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`) packing a `4.3 GiB` `Q4_K_M` GGUF checkpoint into a `3.35 GiB` NF4 arena in `~14 s`.
- **Native 4-Channel RGBA + Img2Img + Runtime LoRA:**
  - Exact tiled RGBA VAE encoder (`42.47 dB` PSNR / `0.9939` SSIM round-trip) and FlowMatch Image-to-Image.
  - Generic runtime LoRA loader (`diffusers` and Kohya/ComfyUI `.safetensors` in `models/loras/`, zero arena repacking, `< 150 MiB` VRAM).
  - Token-chunked SwiGLU MLP unlocking `1536 × 1536` and `2048 × 2048` on 4 GB VRAM.
- **CLI & Local Web Studio:** One-command CLI (`qwen21`) and stateless FastAPI Web UI (`qwen21 serve`) with per-request model unloading + `malloc_trim(0)` (`~70 MiB` idle VRAM).

## Hardware & Software Requirements

- **GPU:** NVIDIA Ampere or newer (`sm_80+`: RTX 30xx, 40xx, 50xx) with **4 GB+ VRAM** (required for `sm_80+` INT8 tensor cores)
- **OS:** Linux `x86_64` (tested on Arch/Ubuntu with NVMe SSD)
- **RAM:** 16 GB+ system RAM (`0.0 MiB` swap enforced by default on `<= 16 GiB` hosts)
- **Python / CUDA:** Python `3.11+`, PyTorch `2.15+` with **CUDA 13.4 (`cu134`)** and **Triton `3.9+`**

## Quick Install

```bash
git clone https://github.com/r4nd0mpp/qwen-image-2.1-lowvram.git
cd qwen-image-2.1-lowvram
./install.sh
```

Or install manually into an existing Python 3.11+ environment with CUDA 13.4 PyTorch already installed:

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

Place your quantized weights in `models/` (or set `QWEN21_ROOT` / pass `--root`):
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

# Text-to-Image (1024x1024, NF4 fast preset ~15-16s denoise, ~1.1 GiB VRAM)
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

## Verified Benchmarks (`RTX 3050 Laptop 4 GB`, `PyTorch 2.15.0+cu134`, `Triton 3.9.0`)

### End-to-End Modes (`1024 × 1024`, `0.0 MiB` Swap)

| Mode | Passes | Denoise | VAE | Peak DiT VRAM | Swap |
|---|---:|---:|---:|---:|---:|
| **NF4 `fast` (`v0.3.0`)** | 6 | **`15.1–16.0 s`** | `3.6–4.0 s` | **`1,116–1,136 MiB` (`1.1 GiB`)** | `0.0 MiB` |
| **NF4 `quality`** | 8 | `~20.0 s` | `3.7 s` | **`~1,130 MiB`** | `0.0 MiB` |
| **GGUF `Q4_K_M` → NF4** | 8 | `~20–24 s` | `3.7 s` | `~1,150–1,558 MiB` | `0.0 MiB` |
| **Img2Img (`strength=0.6`)** | 5 | `~13–15 s` | `1.8 s` enc + `3.5 s` dec | `~1,150 MiB` | `0.0 MiB` |

### CUDA 13.4 / Triton 3.9 Kernel Optimization Progression (32-Block `1024 × 1024` NF4 Step)

| Version | Kernel Milestone | Step (NVMe) | Step (RAM) | Peak DiT VRAM |
|---|---|---:|---:|---:|
| `v0.2.0` | Baseline (CUDA 13.4) | `2.913 s` | `2.803 s` | `1,495 MiB` (`1.46 GiB`) |
| `v0.2.1` | + Fused QK-Norm + 3D RoPE + BHSD | `2.592 s` | `2.478 s` | `1,498 MiB` (`1.46 GiB`) |
| `v0.2.2` | + Fused SwiGLU + ConvRot-256 | `2.559 s` | `2.453 s` | `1,302 MiB` (`1.27 GiB`) |
| `v0.3.0` | + Hybrid Fused INT8 GEMM + BF16 Epilogue | `2.498 s` (`-14.2%`) | `2.391 s` (`-14.7%`) | `1,106 MiB` (`1.08 GiB`) |
| `v0.4.0` | + SageAttention INT8-QK FlashAttention | `2.338 s` (`-19.7%`) | `2.232 s` (`-20.4%`) | `1,151 MiB` (`1.12 GiB`) |
| **`v0.5.0`** | **+ Native `W4A4` INT4 Tensor Cores + SVDQuant (Hybrid / Full)** | **`2.116 s` / `2.084 s` (`-28.5%`)** | **`1.974 s` / `1.796 s` (`-35.9%`)** | **`1,179 MiB` / `962 MiB` (`0.94 GiB`)** |

## Testing

```bash
pytest -q
```

## Roadmap & Research Reports

- [ROADMAP.md](ROADMAP.md) — Full CUDA 13.4 / Triton 3.9 kernel & capability roadmap (`v0.3.0` → `v1.0.0`)
- [docs/PHASE10_CUDA13_KERNEL_RESEARCH.md](docs/PHASE10_CUDA13_KERNEL_RESEARCH.md) — CUDA 13.4 profiler roofline & fused Triton kernel benchmarks
- [docs/PHASE7_QUALITY_AND_SPEED_REPORT.md](docs/PHASE7_QUALITY_AND_SPEED_REPORT.md) — NF4, GGUF, Img2Img & LoRA evaluation

## License

Apache-2.0 — see [LICENSE](LICENSE).
