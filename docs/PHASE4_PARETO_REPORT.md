# Phase 2 & Phase 4 Evaluation Report — Qwen-Image-2.1-Turbo on 4 GB VRAM

**Hardware:** `sqex` — NVIDIA GeForce RTX 3050 Laptop (`SM 8.6`, 3,790 MiB usable VRAM, 95 W TGP), AMD Ryzen 7 6800HS (16T), 14.88 GiB RAM, Micron 2400 PCIe Gen4 NVMe (`4.29 GB/s` cold `O_DIRECT`).  
**Constraints:** `< 2.0 GiB` VRAM (target for `1024²`), `< 2.5 GiB` pinned host RAM, **`0.0 MiB` swap**.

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

---

## 3. Phase 4B — High-Parameter Ceiling & Quality Sweep (`outputs/high_params/high_params_summary.json`)

Evaluated on `typo_book_cover` (typography/OCR) and `rgba_botanical_sticker` (native RGBA alpha):

| Config | Resolution | Tokens | Passes | Denoise (s) | VAE (s) | Total (s) | Peak VRAM (MiB) | Swap | OCR Recall | RGBA Alpha (Transp / Opaque) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `res_1280x1280_8step` | 1280×1280 | 6,400 | 8 | 40.26–40.28 | 6.03–6.13 | **46.29–46.41** | **2,426.7** | 0.0 | **100%** | 61.6% / 37.6% |
| `res_1536x1024_8step` | 1536×1024 | 6,144 | 8 | 38.53–38.63 | 5.42–5.48 | **44.01–44.05** | **2,367.8** | 0.0 | **100%** | 55.0% / 44.3% |
| `res_1536x1536_8step` | 1536×1536 | 9,216 | 8 | OOM (`1.69s`) | — | — | > 3,790 | — | — | — |
| `res_2048x2048_8step` | 2048×2048 | 16,384 | 8 | OOM | — | — | > 3,790 | — | — | — |
| `steps_12_1024` | 1024×1024 | 4,096 | 12 | 52.62–55.29 | 3.69–3.76 | 56.32–59.05 | 2,003.1 | 0.0 | **100%** | 59.2% / 39.8% |
| `steps_16_1024` | 1024×1024 | 4,096 | 16 | 70.51–80.05 | 3.51–3.76 | 74.27–83.56 | 2,001.8 | 0.0 | **100%** | 58.0% / 41.0% |
| `cfg_2.5_8step_1024` | 1024×1024 | 4,096 | 16 | 63.98–77.42 | 3.56–3.66 | 67.64–80.97 | 2,001.9 | 0.0 | **100%** | 65.7% / 33.5% |

**Key Engineering Findings:**
1. **4 GB Native Resolution Ceiling = `6,400` Latent Tokens (`1280 × 1280` / `1536 × 1024`):** Encoded as `max_safe_tokens=6400` in `src/auto_config.py` so `qwen21` blocks OOM configs up front.
2. **Arena Streamer OOM Deadlock Fixed (`src/arena_streamer.py`):** Added `threading.Event` (`stop_ev`) + `None` sentinel wake-up in `finally:` so consumer exceptions fail cleanly in `1.69 s` instead of hanging `_io_worker`.
3. **CUDA vs. NVMe Roofline Conclusion:** `sm_86` INT8 ConvRot-256 compute (`35.6` eff. TOPS, `2.28×` BF16) executes 32 layers in `~1.86 s`, whereas streaming 6.8 GiB/step over Gen4 NVMe (`4.29 GB/s` `O_DIRECT`) sets the `~3.98 s/step` floor at `≤ 1024²`. Further `1024²` speedup requires **halving weight bytes (INT4/NF4)** or **2-tier RAM caching (≥16 GB free RAM)** rather than further CUDA kernel micro-tuning; unlocking `1536²+` on 4 GB requires token-chunked MLP/SDPA.

---

## 4. Phase 4C — 20-Run Stability Soak Test (`outputs/pareto/soak_test.json`)

Completed 20 consecutive `1024 × 1024` runs of the Pareto-optimal `8step_taylorseer_skip2` engine (`exit_code=0`):

| Metric | Measured Result | Target |
| :--- | :--- | :--- |
| **Completed Runs** | **20 / 20** | 20 / 20 |
| **Denoise Latency (p50 / p95 / p99)** | **23.875 s / 31.652 s / 33.102 s** | — |
| **Peak VRAM (Run 1 → Run 20)** | **1,783.8 → 1,784.2 MiB** (`+0.4 MiB` drift) | `< 2,048 MiB`, ~0 drift |
| **Process RSS (Run 1 → Run 20)** | **2,561.8 → 2,562.0 MiB** (`+0.2 MiB` drift) | Stable |
| **Max Swap Delta** | **0.0 MiB** | **0.0 MiB** |
| **GPU Thermal / Power / Clocks** | `70.0 – 77.7 °C` · `55.0 – 69.1 W` · `1,852 – 1,920 MHz` | Stable |
