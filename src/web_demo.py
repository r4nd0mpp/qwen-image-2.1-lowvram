"""
Minimal local web demo for testing Qwen-Image-2.1-Turbo (`qwen21 serve`).
Single-GPU lock prevents concurrent requests from exceeding 4 GB VRAM.
"""

import os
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
_GPU_LOCK = threading.Lock()

app = FastAPI(title="Qwen-Image-2.1-Turbo 4 GB Demo")


class GenerateRequest(BaseModel):
    prompt: str
    preset: str = "fast"
    seed: int = 1001
    rgba: bool = False
    width: Optional[int] = None
    height: Optional[int] = None


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>qwen21 — 4 GB VRAM Demo</title>
<style>
  :root { --bg:#0d1016; --card:#151a23; --border:#252d3d; --text:#e6edf3; --muted:#8b949e; --accent:#4f8cff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:24px auto; padding:0 16px; }
  header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:16px; }
  h1 { font-size:18px; margin:0; font-weight:600; }
  .badge { font-size:12px; color:var(--muted); background:var(--card); border:1px solid var(--border); padding:5px 10px; border-radius:6px; }
  .grid { display:grid; grid-template-columns:360px 1fr; gap:16px; }
  @media (max-width:820px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  textarea, select, input[type=number] { width:100%; background:#0b0e14; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-size:13px; font-family:inherit; }
  textarea { min-height:96px; resize:vertical; }
  .row { display:flex; gap:10px; align-items:center; }
  .row > * { flex:1; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .chip { font-size:11px; background:#0b0e14; color:var(--muted); border:1px solid var(--border); border-radius:999px; padding:4px 9px; cursor:pointer; }
  .chip:hover { color:var(--text); border-color:var(--accent); }
  .check { display:flex; align-items:center; gap:8px; margin-top:12px; font-size:13px; cursor:pointer; }
  button.primary { width:100%; margin-top:14px; background:var(--accent); color:#fff; border:none; border-radius:7px; padding:10px; font-size:14px; font-weight:600; cursor:pointer; }
  button.primary:disabled { opacity:0.5; cursor:wait; }
  .preview { min-height:420px; display:flex; align-items:center; justify-content:center; border-radius:8px; overflow:hidden; background:#0b0e14; border:1px solid var(--border); }
  .preview.checker { background-image:linear-gradient(45deg,#1d2330 25%,transparent 25%),linear-gradient(-45deg,#1d2330 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#1d2330 75%),linear-gradient(-45deg,transparent 75%,#1d2330 75%); background-size:20px 20px; background-position:0 0,0 10px,10px -10px,-10px 0; }
  .preview img { max-width:100%; max-height:640px; display:block; }
  .stats { margin-top:10px; font-size:12px; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; }
  .err { color:#ff6b6b; font-size:13px; margin-top:10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Qwen-Image-2.1-Turbo · 4 GB VRAM Demo</h1>
    <div id="hw" class="badge">Detecting hardware...</div>
  </header>
  <div class="grid">
    <div class="card">
      <label for="prompt">Prompt</label>
      <textarea id="prompt">Minimalist Swiss modernist book cover with bold clean typography reading 'ARCHITECTURAL ACOUSTICS' at top and 'SYMPOSIUM 2026 — ZURICH' at bottom, matte off-white paper texture</textarea>
      <div class="chips">
        <span class="chip" onclick="setSample('typo')">Typography</span>
        <span class="chip" onclick="setSample('rgba')">RGBA Sticker</span>
        <span class="chip" onclick="setSample('wide')">3:2 Widescreen</span>
        <span class="chip" onclick="setSample('portrait')">Portrait</span>
      </div>
      <label for="preset">Preset (auto-configured for your GPU)</label>
      <select id="preset"></select>
      <div class="row">
        <div>
          <label for="seed">Seed</label>
          <input id="seed" type="number" value="1001" />
        </div>
      </div>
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
  typo: { p: "Minimalist Swiss modernist book cover with bold clean typography reading 'ARCHITECTURAL ACOUSTICS' at top and 'SYMPOSIUM 2026 — ZURICH' at bottom, matte off-white paper texture", preset: "fast", rgba: false },
  rgba: { p: "Detailed botanical illustration of a eucalyptus wreath with watercolor leaves, die-cut sticker style, isolated on a pure transparent background", preset: "fast", rgba: true },
  wide: { p: "Sunlit Kyoto wooden alleyway at golden hour with warm paper lanterns, wet stone reflections, shallow depth of field, 35mm film photography", preset: "wide", rgba: false },
  portrait: { p: "Close-up editorial portrait of a ceramicist shaping clay on a pottery wheel, natural window light, crisp skin and clay texture", preset: "fast", rgba: false }
};
function setSample(k){
  document.getElementById('prompt').value = SAMPLES[k].p;
  document.getElementById('preset').value = SAMPLES[k].preset;
  document.getElementById('rgba').checked = SAMPLES[k].rgba;
}
async function loadInfo(){
  const r = await fetch('/api/info'); const d = await r.json();
  const hw = d.config.hardware;
  document.getElementById('hw').textContent = `${hw.gpu_name} (${hw.vram_total_mb} MiB) · ${d.config.tier} · max ${d.config.max_safe_tokens} tok`;
  const sel = document.getElementById('preset');
  d.presets.forEach(p => {
    const o = document.createElement('option');
    o.value = p.name;
    o.textContent = `${p.name} — ${p.width}x${p.height} (~${p.est_vram_mb} MiB)`;
    if (p.name === 'fast') o.selected = true;
    sel.appendChild(o);
  });
}
async function runGen(){
  const btn = document.getElementById('go'), err = document.getElementById('err'), prev = document.getElementById('preview'), st = document.getElementById('stats');
  err.textContent = ''; btn.disabled = true; btn.textContent = 'Generating (~25-46s)...';
  const rgba = document.getElementById('rgba').checked;
  prev.className = rgba ? 'preview checker' : 'preview';
  try {
    const r = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt: document.getElementById('prompt').value,
        preset: document.getElementById('preset').value,
        seed: parseInt(document.getElementById('seed').value || '1001', 10),
        rgba
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Generation failed');
    prev.innerHTML = `<img src="${d.image_url}?t=${Date.now()}" alt="Generated" />`;
    st.innerHTML = `<span><b>Total:</b> ${d.total_s}s (TE ${d.text_encode_s}s + DiT ${d.denoise_s}s + VAE ${d.vae_s}s)</span>`
      + `<span><b>Peak VRAM:</b> ${d.dit_peak_vram_mb} MiB</span>`
      + `<span><b>RSS:</b> ${d.rss_mb} MiB · <b>Swap:</b> ${d.swap_mb} MiB</span>`
      + `<a href="${d.image_url}" download style="color:var(--accent)">Download PNG</a>`;
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Generate';
  }
}
loadInfo();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/info")
def api_info():
    cfg = auto_config(preset="fast", base_dir=DEFAULT_ROOT)
    return {
        "config": cfg.to_dict(),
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
    try:
        auto_config(preset=req.preset, width=req.width, height=req.height, base_dir=DEFAULT_ROOT)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    from src.cli import generate_image

    os.makedirs(OUT_DIR, exist_ok=True)
    fname = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    out_path = os.path.join(OUT_DIR, fname)

    with _GPU_LOCK:
        res = generate_image(
            prompt=req.prompt,
            output_path=out_path,
            preset=req.preset,
            width=req.width,
            height=req.height,
            seed=req.seed,
            rgba=req.rgba,
            base_dir=DEFAULT_ROOT,
        )
    res["image_url"] = f"/api/images/{fname}"
    return res


@app.get("/api/images/{filename}")
def api_image(filename: str):
    safe = os.path.basename(filename)
    path = os.path.join(OUT_DIR, safe)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


def run_server(host: str = "127.0.0.1", port: int = 7860):
    import uvicorn
    uvicorn.run(app, host=host, port=port)
