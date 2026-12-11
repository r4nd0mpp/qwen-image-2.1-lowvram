# Changelog

## [0.2.0] - 2026-12-11

### Added
- **Group-128 NF4 ConvRot-256 engine (`src/nf4_arena.py`):** `0.584 ms` Triton NF4→INT8 unpack kernel cutting DiT arena size by 49% (`6.60 GiB` → `3.35 GiB`) and running `1024 × 1024` 6-pass generation in `~17.4–18.4 s` at `~1.5 GiB` VRAM.
- **Pure-PyTorch GGUF v3 → NF4 packer (`src/gguf_packer.py`):** Supports `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, and `F32` checkpoints via `qwen21 pack-gguf` and `--precision gguf_nf4`.
- **Tiled RGBA VAE encoder & FlowMatch Img2Img (`src/vae_encoder.py`):** Exact `42.47 dB` PSNR / `0.9939` SSIM round-trip and `--init-image` / `--strength` editing in CLI and Web Studio.
- **Generic runtime LoRA loader (`src/lora_loader.py`):** Supports `diffusers` and Kohya/ComfyUI `.safetensors` in `models/loras/` with zero arena repacking (`< 150 MiB` VRAM).
- **Token-chunked SwiGLU MLP:** Unlocks `1536 × 1536` and `2048 × 2048` on 4 GB VRAM.
- **Public installer & diagnostics:** One-command `install.sh` (**PyTorch 2.15+cu134** / CUDA 13.4 + Triton 3.9), `qwen21 doctor` (`sm_80+` preflight), `qwen21 setup`, Apache-2.0 `LICENSE`, and full `README.md`.

### Changed
- Removed hardcoded local paths across `src/` in favor of relative resolution and `QWEN21_ROOT`.
- Verified end-to-end on Python 3.12 + PyTorch `2.15.0+cu134` + Triton `3.9.0` (`10/10` tests passing, `0.0 MiB` swap).
- Removed persistent history gallery from Web Studio for clean stateless local runs and lean idle memory (`libc.malloc_trim(0)`).

## [0.1.0] - 2026-12-10
- Initial `sm_86` INT8 ConvRot-256 Triton engine, 3-tier NVMe `O_DIRECT` block streamer, streaming Qwen3-VL-8B text encoder, tiled RGBA VAE decoder, Pareto presets, `qwen21` CLI, and FastAPI Web Studio.
