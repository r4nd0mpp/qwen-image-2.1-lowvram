# Phase 2 & Phase 4 Evaluation Report — Qwen-Image-2.1-Turbo on 4 GB VRAM

**Hardware:** `sqex` — NVIDIA GeForce RTX 3050 Laptop (`SM 8.6`, 3,790 MiB usable VRAM, 95 W TGP), AMD Ryzen 7 6800HS, 14 GiB system RAM, Micron 2400 PCIe Gen4 NVMe (`4.29 GB/s` cold `O_DIRECT`).  
**Constraints:** `< 2.0 GiB` VRAM (target), `< 2.5 GiB` pinned host RAM, **`0.0 MiB` swap**.

---

## 1. Phase 2 — 10-Prompt `1024 × 1024` 8-Step INT8 ConvRot Baseline

Run across all 10 locked prompts in `eval/prompts.json` (`outputs/baseline_int8_convrot/metrics.json`, `405.1 s` total wall-clock):

| Prompt ID | Category | Text Encode (s) | Denoise 8-Step (s) | Cached Step (s) | DiT Peak VRAM (MiB) | VAE Decode (s) | VAE VRAM (MiB) | RSS (MiB) | Swap (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `typo_cafe_sign` | dense_typography | 0.018 (cache) | 39.402 (warmup) | 4.819 | 1,923.3 | 3.600 | 1,366.7 | 2,710.9 | 0.0 |
| `typo_book_cover` | dense_typography | 5.392 | 31.826 | 3.978 | 1,894.1 | 3.514 | 1,366.7 | 2,710.9 | 0.0 |
| `portrait_hands_artisan` | faces_and_hands | 2.657 | 31.817 | 3.976 | 1,887.6 | 3.513 | 1,366.7 | 2,710.9 | 0.0 |
| `portrait_dual_expression` | faces_and_hands | 2.656 | 32.100 | 4.014 | 1,889.7 | 3.513 | 1,366.7 | 2,711.4 | 0.0 |
| `texture_watch_macro` | fine_textures | 3.494 | 31.984 | 3.998 | 1,882.5 | 3.516 | 1,366.7 | 2,711.9 | 0.0 |
| `texture_silk_embroidery` | fine_textures | 3.662 | 32.011 | 4.001 | 1,878.8 | 3.512 | 1,366.7 | 2,712.4 | 0.0 |
| `spatial_desk_flatlay` | spatial_layout | 3.501 | 32.049 | 4.006 | 1,899.2 | 3.514 | 1,366.7 | 2,712.9 | 0.0 |
| `spatial_architectural_perspective` | spatial_layout | 3.659 | 32.060 | 4.000 | 1,897.8 | 3.516 | 1,366.7 | 2,713.4 | 0.0 |
| `rgba_botanical_sticker` | rgba_transparency | 3.711 | 32.150 | 4.019 | 1,880.3 | 3.516 | 1,366.7 | 2,714.8 | 0.0 |
| `rgba_glass_bottle` | rgba_transparency | 3.702 | 31.922 | 3.990 | 1,878.1 | 3.518 | 1,366.7 | 2,715.5 | 0.0 |

**Baseline Summary & Quality Checks:**
- **Steady-state denoise (prompts 2–10):** `31.82 – 32.15 s` (`3.98 – 4.02 s/step`), `1,878 – 1,923 MiB` peak VRAM.
- **Tiled RGBA VAE decode (`512` tile / `384` stride):** `3.51 – 3.60 s`, `1,366.7 MiB` peak VRAM.
- **Host memory:** `2,710.9 – 2,715.5 MiB` RSS, **`0.0 MiB` swap** across all 10 runs.
- **RGBA Alpha Verification:** `rgba_botanical_sticker.png` (`59.6%` transparent `<20`, `39.4%` opaque `>235`) and `rgba_glass_bottle.png` (`67.6%` transparent, `32.0%` opaque) both decoded with clean native alpha channels.
- **Typography OCR Verification (Tesseract):** `typo_book_cover.png` achieved `100%` keyword recall (`ARCHITECTURAL ACOUSTICS SYMPOSIUM 2026 — ZURICH`); `typo_cafe_sign.png` read `MORNING ROAST`, `ESPRESSO $250`, `FLATWHITE $325`, `ICED MATCHA $375`, `6PM`.

---

## 2. Phase 4A — 5-Config Pareto Frontier Sweep (`outputs/pareto/pareto_summary.json`)

Evaluated across all 10 prompts against the 8-step `1024 × 1024` INT8 ConvRot reference:

| Operating Point | Resolution | DiT Passes | Mean Denoise (s) | Mean VAE (s) | Mean Total (s) | Peak VRAM (MiB) | Mean PSNR (dB) | Mean SSIM | OCR Recall |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8-step baseline (ref)** | 1024² | 8 | 32.00 | 3.52 | 35.52 | 1,923.3 | Ref | Ref | 92.9% |
| **`8step_taylorseer_skip2`** | **1024²** | **6** | **24.84** | **3.68** | **28.51** | **1,849.7** | **25.65** | **0.9294** | 85.7% |
| `8step_taylorseer_skip3` | 1024² | 5 | 21.39 | 3.58 | 24.97 | 1,849.5 | 19.85 | 0.8362 | **100%** |
| `6step_turbo` | 1024² | 6 | 25.73 | 3.61 | 29.35 | 1,849.5 | 20.62 | 0.8398 | **100%** |
| `4step_turbo` | 1024² | 4 | 16.84 | 3.57 | 20.41 | 1,849.5 | 15.97 | 0.7064 | 85.7% |
| `512_draft_8step` | 512² | 8 | 32.03 | 0.58 | 32.61 | **1,150.3** | 11.21 | 0.4632 | 92.9% |

**Key Findings:**
1. **Pareto Winner (`8step_taylorseer_skip2`):** Using 1st-order TaylorSeer velocity extrapolation on steps 3 & 5 achieves **28.51 s** end-to-end (`1.25×` faster than 8-step reference) while preserving **25.65 dB PSNR / 0.9294 SSIM** — outperforming `6step_turbo` at the same 6 DiT passes by **+5.03 dB PSNR** and **+0.090 SSIM**.
2. **NVMe Bandwidth Roofline Proven:** Dropping resolution from `1024²` to `512²` cuts peak VRAM from `1,850 MiB` to `1,150 MiB` and VAE decode from `3.58 s` to `0.58 s`, yet DiT denoise stays flat at `32.03 s` (`~4.0 s/step`), confirming that `≤ 1024²` inference is bound by streaming 6.8 GiB of DiT weights over PCIe Gen4 NVMe (`4.29 GB/s`), not GPU compute.

---

## 3. Engineering Bug Found & Fixed During High-Parameter Stress Testing

- **Deadlock in `src/arena_streamer.py` (`stream_blocks`) on Consumer Exception:** When a caller raised `torch.cuda.OutOfMemoryError` inside `for bidx, gpu_buf in streamer.stream_blocks()`, the generator's `finally: th.join()` blocked indefinitely because the background `_io_worker` thread was waiting on `free_q.get()`.
- **Fix:** Added a `threading.Event` (`stop_ev`) and pushed a `None` sentinel into `free_q` in `finally:` with `th.join(timeout=5.0)`, ensuring OOMs fail cleanly in `< 2 s` without hanging.
- **Early High-Resolution Findings (verified before full suite):**
  - `1280 × 1280` (6,400 tokens, 8-step): **40.20 – 40.40 s** (`5.02 – 5.05 s/pass`), **2,434.8 MiB peak VRAM**, `0.0 MiB` swap.
  - `1536 × 1024` (6,144 tokens, 8-step, 3:2 widescreen): **38.09 – 38.11 s** (`4.76 s/pass`), **2,375.9 MiB peak VRAM**, `0.0 MiB` swap.
  - `1536 × 1536` (9,216 tokens): hits the 4 GB VRAM ceiling cleanly (`CUDA out of memory`, failed fast in `1.69 s`).

---

## 4. Phase 4B High-Parameter Suite & 20-Run Soak Test (Active Job)

- **Preliminary Soak Telemetry (Runs 1–13 from initial run):** Peak VRAM locked at **1,792.3 MiB** (`0.0 MiB` drift), RSS at **2,691.5 MiB**, **`0.0 MiB` swap**; laptop EC power throttling (`67 W / 1,920 MHz` → `29.5 W / 900–1,300 MHz` on runs 5–11) added only `+2.1 s` (`23.7 s → 26.0 s`) due to NVMe streaming masking GPU clock drops.
- **Full `outputs/high_params/high_params_summary.json` & 20-run `outputs/pareto/soak_test.json`:** Currently running in `phase4_high_params_and_soak_v2`.
