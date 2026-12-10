"""
Minimal local web demo for testing Qwen-Image-2.1-Turbo (`qwen21 serve`).
Defaults to Group-128 NF4 ConvRot-256 + TaylorSeer fast mode (~21s 1024x1024, <1.5 GiB VRAM),
with one-click switch to INT8 max-fidelity, norm-rescaled CFG, random seeds, JSONL run history,
and automatic model unload + malloc_trim(0) after every request for minimal idle RAM.
"""

import ctypes
import gc
import json
import os
import random
import threading
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.auto_config import PRESETS, auto_config

DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(DEFAULT_ROOT, "outputs", "web_demo")
HISTORY_PATH = os.path.join(OUT_DIR, "history.jsonl")
_GPU_LOCK = threading.Lock()
_WARM_DIT = None

app = FastAPI(title="Qwen-Image-2.1-Turbo 4 GB Demo")


def _trim_host_ram():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class GenerateRequest(BaseModel):
    prompt: str
    preset: str = "fast"
    precision: str = "nf4"
    seed: int = -1
    rgba: bool = False
    guidance_scale: float = 1.0
    negative_prompt: str = ""
    width: Optional[int] = None
    height: Optional[int] = None


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen-Image-2.1-Turbo · 4 GB VRAM Demo</title>
<style>
  :root { --bg:#0f1115; --card:#171a21; --border:#262b36; --text:#e8ecf2; --muted:#9aa3b2; --accent:#4f8cff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:24px auto; padding:0 16px; }
  header { display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin-bottom:16px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0; font-weight:600; }
  .hw { font-size:12px; color:var(--muted); }
  .grid { display:grid; grid-template-columns:360px 1fr; gap:16px; }
  @media (max-width:820px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  label:first-child { margin-top:0; }
  textarea, select, input[type=number], input[type=text] {
    width:100%; background:#0c0e12; color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:8px 10px; font-size:13px; font-family:inherit;
  }
  textarea { min-height:92px; resize:vertical; }
  .row { display:flex; gap:8px; align-items:center; }
  .row > * { flex:1; }
  .check { display:flex; align-items:center; gap:8px; margin-top:10px; font-size:13px; color:var(--text); cursor:pointer; }
  .check input { width:auto; }
  .hint { font-size:11px; color:var(--muted); margin-top:4px; line-height:1.35; }
  .samples { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .chip { background:#1f2430; border:1px solid var(--border); color:var(--text); border-radius:999px;
          padding:4px 10px; font-size:11px; cursor:pointer; }
  .chip:hover { border-color:var(--accent); }
  button.primary {
    width:100%; margin-top:14px; padding:10px; border:0; border-radius:8px;
    background:var(--accent); color:#fff; font-weight:600; font-size:14px; cursor:pointer;
  }
  button.primary:disabled { opacity:.55; cursor:wait; }
  .preview {
    min-height:420px; display:flex; align-items:center; justify-content:center;
    border-radius:8px; overflow:hidden; background:#0c0e12; border:1px dashed var(--border);
  }
  .preview.checker {
    background-image: linear-gradient(45deg, #222 25%, transparent 25%),
      linear-gradient(-45deg, #222 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #222 75%),
      linear-gradient(-45deg, transparent 75%, #222 75%);
    background-size: 20px 20px;
    background-position: 0 0, 0 10px, 10px -10px, -10px 0;
  }
  .preview img { max-width:100%; max-height:70vh; display:block; }
  .stats { display:flex; flex-wrap:wrap; gap:10px; margin-top:12px; font-size:12px; color:var(--muted); }
  .stat { background:#0c0e12; border:1px solid var(--border); border-radius:6px; padding:5px 8px; }
  .err { color:#ff6b6b; font-size:13px; margin-top:8px; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Qwen-Image-2.1-Turbo · 4 GB VRAM</h1>
    <div id="hw" class="hw">Detecting hardware...</div>
  </header>
  <div class="grid">
    <div class="card">
      <label for="prompt">Prompt (descriptive English/Chinese scenes work best)</label>
      <textarea id="prompt" placeholder="Describe subject, setting, lighting, composition, and style..."></textarea>
      <div class="samples">
        <span class="chip" onclick="setSample('typo')">Book Cover (OCR)</span>
        <span class="chip" onclick="setSample('rgba')">RGBA Sticker</span>
        <span class="chip" onclick="setSample('wide')">Kyoto 3:2</span>
        <span class="chip" onclick="setSample('uhd')">Watch 1536²</span>
      </div>
      <div class="row">
        <div>
          <label for="preset">Preset</label>
          <select id="preset"></select>
        </div>
        <div>
          <label for="precision">Precision</label>
          <select id="precision">
            <option value="nf4" selected>NF4 Fast (~21s, 1.5 GiB)</option>
            <option value="int8">INT8 Max Fidelity (~28-32s)</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div>
          <label for="cfg">Guidance (CFG: <span id="cfgVal">1.0</span>)</label>
          <input id="cfg" type="range" min="1.0" max="2.5" step="0.5" value="1.0" oninput="document.getElementById('cfgVal').textContent=parseFloat(this.value).toFixed(1)" style="width:100%" />
        </div>
        <div>
          <label for="seed">Seed</label>
          <input id="seed" type="number" value="1001" disabled />
        </div>
      </div>
      <div class="hint">Turbo is distilled for CFG 1.0 (1× speed, cleanest lighting). CFG &gt; 1.0 uses norm-rescaled CFG (2× slower).</div>
      <label class="check"><input id="randSeed" type="checkbox" checked onchange="document.getElementById('seed').disabled=this.checked" /> Randomize seed each run</label>
      <label for="neg">Negative Prompt (active when CFG &gt; 1.0)</label>
      <input id="neg" type="text" placeholder="blurry, distorted, extra fingers, watermark" />
      <label class="check"><input id="rgba" type="checkbox" /> Native RGBA transparent PNG</label>
      <button id="go" class="primary" onclick="runGen()">Generate</button>
      <div id="err" class="err"></div>
    </div>
    <div class="card">
      <div id="preview" class="preview"><span style="color:var(--muted);font-size:13px">Output will appear here</span></div>
      <div id="stats" class="stats"></div>
    </div>
  </div>
</div>
<script>
const SAMPLES = {
  typo: { p: "Minimalist Swiss modernist book cover with bold clean typography reading 'ARCHITECTURAL ACOUSTICS' at top and 'SYMPOSIUM 2026 — ZURICH' at bottom, matte off-white paper texture", preset: "fast", precision: "int8", rgba: false, cfg: 1.0 },
  rgba: { p: "Detailed botanical illustration of a eucalyptus wreath with watercolor leaves, die-cut sticker style, isolated on a pure transparent background", preset: "fast", precision: "nf4", rgba: true, cfg: 1.0 },
  wide: { p: "Sunlit Kyoto wooden alleyway at golden hour with warm paper lanterns, wet stone reflections, shallow depth of field, 35mm film photography", preset: "wide", precision: "nf4", rgba: false, cfg: 1.0 },
  uhd:  { p: "Macro editorial photograph of an open mechanical wristwatch showing brass gears and blued steel screws, dramatic studio lighting", preset: "uhd", precision: "nf4", rgba: false, cfg: 1.0 }
};
function setSample(k){
  document.getElementById('prompt').value = SAMPLES[k].p;
  document.getElementById('preset').value = SAMPLES[k].preset;
  document.getElementById('precision').value = SAMPLES[k].precision;
  document.getElementById('rgba').checked = SAMPLES[k].rgba;
  document.getElementById('cfg').value = SAMPLES[k].cfg;
  document.getElementById('cfgVal').textContent = SAMPLES[k].cfg.toFixed(1);
}
async function loadInfo(){
  const r = await fetch('/api/info'); const d = await r.json();
  const hw = d.config.hardware;
  document.getElementById('hw').textContent = `${hw.gpu_name} (${hw.vram_total_mb} MiB) · ${d.config.tier} · NF4=${d.nf4_ready ? 'ready' : 'off'}`;
  const sel = document.getElementById('preset');
  d.presets.forEach(p => {
    const o = document.createElement('option');
    o.value = p.name;
    o.textContent = `${p.name} — ${p.width}x${p.height}`;
    if (p.name === 'fast') o.selected = true;
    sel.appendChild(o);
  });
}
async function runGen(){
  const btn = document.getElementById('go'), err = document.getElementById('err'), prev = document.getElementById('preview'), st = document.getElementById('stats');
  err.textContent = ''; btn.disabled = true; btn.textContent = 'Generating...';
  const rgba = document.getElementById('rgba').checked;
  const randSeed = document.getElementById('randSeed').checked;
  prev.className = rgba ? 'preview checker' : 'preview';
  try {
    const r = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt: document.getElementById('prompt').value,
        preset: document.getElementById('preset').value,
        precision: document.getElementById('precision').value,
        seed: randSeed ? -1 : (parseInt(document.getElementById('seed').value, 10) || 1001),
        rgba: rgba,
        guidance_scale: parseFloat(document.getElementById('cfg').value) || 1.0,
        negative_prompt: document.getElementById('neg').value || ''
      })
    });
    const txt = await r.text();
    let d;
    try { d = JSON.parse(txt); } catch (_) { throw new Error(`HTTP ${r.status}: ${txt.slice(0, 200)}`); }
    if (!r.ok) throw new Error(d.detail || 'Generation failed');
    document.getElementById('seed').value = d.seed;
    prev.innerHTML = `<img src="${d.image_url}?t=${Date.now()}" alt="Generated image" />`;
    st.innerHTML = [
      `Total: <b>${d.total_s}s</b>`,
      `Denoise: <b>${d.denoise_s}s</b>`,
      `TE: <b>${d.text_encode_s}s</b>`,
      `Prec: <b>${d.precision.toUpperCase()}</b>`,
      `Seed: <b>${d.seed}</b>`,
      `CFG: <b>${d.guidance_scale}</b>`,
      `VRAM: <b>${d.dit_peak_vram_mb} MiB</b>`,
      `Swap: <b>${d.swap_mb} MiB</b>`
    ].map(x => `<span class="stat">${x}</span>`).join('');
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Generate';
  }
}
loadInfo();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/info")
def api_info():
    cfg = auto_config(preset="fast", base_dir=DEFAULT_ROOT)
    nf4_ready = os.path.exists(os.path.join(DEFAULT_ROOT, "models/arena_dit_nf4/dit_blocks_nf4_manifest.json"))
    return {
        "config": cfg.to_dict(),
        "nf4_ready": nf4_ready,
        "presets": [
            {
                "name": p.name,
                "width": p.width,
                "height": p.height,
                "est_vram_mb": p.est_vram_mb,
                "description": p.description,
            }
            for p in PRESETS.values()
        ],
    }


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if req.precision not in ("nf4", "int8"):
        raise HTTPException(status_code=400, detail="Precision must be 'nf4' or 'int8'.")
    try:
        auto_config(preset=req.preset, width=req.width, height=req.height, base_dir=DEFAULT_ROOT)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    from src.cli import generate_image

    os.makedirs(OUT_DIR, exist_ok=True)
    seed = random.randint(1, 2**31 - 1) if req.seed < 0 else req.seed
    fname = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    out_path = os.path.join(OUT_DIR, fname)

    try:
        with _GPU_LOCK:
            res = generate_image(
                prompt=req.prompt,
                output_path=out_path,
                preset=req.preset,
                width=req.width,
                height=req.height,
                seed=seed,
                rgba=req.rgba,
                guidance_scale=req.guidance_scale,
                negative_prompt=req.negative_prompt,
                base_dir=DEFAULT_ROOT,
                warm_dit=None,
                precision=req.precision,
            )
            _trim_host_ram()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

    res["image_url"] = f"/api/images/{fname}"
    # Append full record to history.jsonl for reproducibility & debugging
    try:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "file": fname, "prompt": req.prompt, "negative_prompt": req.negative_prompt, **res}
        with open(HISTORY_PATH, "a") as hf:
            hf.write(json.dumps(rec) + "\n")
    except Exception:
        pass
    return res


@app.get("/api/images/{filename}")
def api_image(filename: str):
    safe = os.path.basename(filename)
    path = os.path.join(OUT_DIR, safe)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


@app.post("/api/unload")
def api_unload():
    global _WARM_DIT
    import torch
    with _GPU_LOCK:
        if _WARM_DIT is not None:
            _WARM_DIT.close()
            _WARM_DIT = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _trim_host_ram()
    return {"status": "unloaded"}


def run_server(host: str = "127.0.0.1", port: int = 7860):
    import uvicorn
    uvicorn.run(app, host=host, port=port)
