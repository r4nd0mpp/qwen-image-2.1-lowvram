"""
Local web demo for Qwen-Image-2.1-Turbo (`qwen21 serve`) on 4 GB VRAM.

Features:
  - Group-128 NF4 (~21s, <1.5 GiB VRAM) & INT8 Max Fidelity (~28-35s, <1.93 GiB VRAM)
  - Text-to-Image (T2I), Native RGBA, and FlowMatch Image-to-Image (Upload + Strength)
  - Generic Runtime LoRA Loader (auto-scans `models/loras/*.safetensors`)
  - Photographic prompt-builder chips + norm-rescaled CFG + random seed toggle
  - Persistent history gallery (`outputs/web_demo/history.jsonl`) with Reuse & Img2Img handoff
  - Auto-unload + `libc.malloc_trim(0)` after every request for minimal idle RAM
"""

import base64
import ctypes
import gc
import io
import json
import os
import random
import tempfile
import threading
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.auto_config import PRESETS, auto_config
from src.lora_loader import list_available_loras

DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(DEFAULT_ROOT, "outputs", "web_demo")
HISTORY_PATH = os.path.join(OUT_DIR, "history.jsonl")
_GPU_LOCK = threading.Lock()
_WARM_DIT = None

app = FastAPI(title="Qwen-Image-2.1-Turbo 4 GB Studio")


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
    init_image_b64: Optional[str] = None
    init_image_file: Optional[str] = None
    strength: float = 0.65
    lora: Optional[str] = None
    lora_strength: float = 1.0


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen-Image-2.1-Turbo · 4 GB VRAM Studio</title>
<style>
  :root { --bg:#0f1115; --card:#171a21; --border:#262b36; --text:#e8ecf2; --muted:#9aa3b2; --accent:#4f8cff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1080px; margin:20px auto; padding:0 16px; }
  header { display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin-bottom:14px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0; font-weight:600; }
  .hw { font-size:12px; color:var(--muted); }
  .grid { display:grid; grid-template-columns:380px 1fr; gap:16px; }
  @media (max-width:860px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  label:first-child { margin-top:0; }
  textarea, select, input[type=number], input[type=text] {
    width:100%; background:#0c0e12; color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:7px 10px; font-size:13px; font-family:inherit;
  }
  textarea { min-height:84px; resize:vertical; }
  .row { display:flex; gap:8px; align-items:center; }
  .row > * { flex:1; }
  .check { display:flex; align-items:center; gap:8px; margin-top:8px; font-size:13px; color:var(--text); cursor:pointer; }
  .check input { width:auto; }
  .hint { font-size:11px; color:var(--muted); margin-top:4px; line-height:1.35; }
  .chips { display:flex; flex-wrap:wrap; gap:5px; margin-top:6px; }
  .chip { background:#1f2430; border:1px solid var(--border); color:var(--text); border-radius:999px;
          padding:3px 9px; font-size:11px; cursor:pointer; }
  .chip:hover { border-color:var(--accent); }
  .chip.style { background:#182132; border-color:#2a3a58; color:#bcd4ff; }
  button.primary {
    width:100%; margin-top:14px; padding:10px; border:0; border-radius:8px;
    background:var(--accent); color:#fff; font-weight:600; font-size:14px; cursor:pointer;
  }
  button.primary:disabled { opacity:.55; cursor:wait; }
  button.ghost {
    background:#1f2430; border:1px solid var(--border); color:var(--text);
    border-radius:6px; padding:5px 9px; font-size:12px; cursor:pointer;
  }
  button.ghost:hover { border-color:var(--accent); }
  .img2img-box { margin-top:10px; padding:10px; background:#0c0e12; border:1px solid var(--border); border-radius:8px; }
  .img2img-thumb { max-height:90px; border-radius:6px; margin-top:6px; display:none; }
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
  .preview img { max-width:100%; max-height:68vh; display:block; }
  .stats { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; font-size:12px; color:var(--muted); }
  .stat { background:#0c0e12; border:1px solid var(--border); border-radius:6px; padding:4px 8px; }
  .err { color:#ff6b6b; font-size:13px; margin-top:8px; white-space:pre-wrap; }
  .gallery-wrap { margin-top:16px; }
  .gallery-title { font-size:13px; color:var(--muted); margin-bottom:8px; display:flex; justify-content:space-between; }
  .gallery { display:grid; grid-template-columns:repeat(auto-fill, minmax(110px, 1fr)); gap:10px; }
  .gitem { background:#0c0e12; border:1px solid var(--border); border-radius:8px; overflow:hidden; font-size:11px; }
  .gitem img { width:100%; height:96px; object-fit:cover; display:block; cursor:pointer; }
  .gitem .gact { display:flex; gap:4px; padding:4px; }
  .gitem .gact button { flex:1; font-size:10px; padding:3px 4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Qwen-Image-2.1-Turbo · 4 GB VRAM Studio</h1>
    <div id="hw" class="hw">Detecting hardware...</div>
  </header>
  <div class="grid">
    <div class="card">
      <label for="prompt">Prompt (descriptive visual captions work best)</label>
      <textarea id="prompt" placeholder="Describe subject, setting, lighting, composition, and style..."></textarea>
      <div class="chips">
        <span class="chip" onclick="setSample('typo')">Book Cover</span>
        <span class="chip" onclick="setSample('rgba')">RGBA Sticker</span>
        <span class="chip" onclick="setSample('wide')">Kyoto 3:2</span>
        <span class="chip" onclick="setSample('uhd')">Watch 1536²</span>
      </div>
      <div class="chips">
        <span class="chip style" onclick="addStyle('close-up 85mm portrait photography, natural skin texture, shallow depth of field')">+ 85mm Portrait</span>
        <span class="chip style" onclick="addStyle('warm golden hour sunlight, soft cinematic shadows')">+ Golden Hour</span>
        <span class="chip style" onclick="addStyle('crisp studio editorial lighting, clean backdrop')">+ Studio</span>
        <span class="chip style" onclick="addStyle('35mm film grain, Kodak Portra 400 color palette')">+ 35mm Film</span>
      </div>

      <div class="row">
        <div>
          <label for="preset">Preset</label>
          <select id="preset"></select>
        </div>
        <div>
          <label for="precision">Precision</label>
          <select id="precision">
            <option value="nf4" selected>Turbo NF4 (~21s, 1.5 GiB)</option>
            <option value="int8">Turbo INT8 (~28-35s, Max Fidelity)</option>
            <option value="gguf_nf4">GGUF Q4_K_M → NF4 (~21s, 1.5 GiB)</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="cfg">CFG: <span id="cfgVal">1.0</span></label>
          <input id="cfg" type="range" min="1.0" max="2.5" step="0.5" value="1.0" oninput="document.getElementById('cfgVal').textContent=parseFloat(this.value).toFixed(1)" style="width:100%" />
        </div>
        <div>
          <label for="seed">Seed</label>
          <input id="seed" type="number" value="1001" disabled />
        </div>
      </div>
      <label class="check"><input id="randSeed" type="checkbox" checked onchange="document.getElementById('seed').disabled=this.checked" /> Randomize seed each run</label>

      <div class="img2img-box">
        <div class="row" style="justify-content:space-between">
          <span style="font-size:12px;color:var(--muted)">Img2Img Reference (optional)</span>
          <button class="ghost" type="button" onclick="clearInitImg()">Clear</button>
        </div>
        <input id="initFile" type="file" accept="image/*" style="margin-top:6px;font-size:12px" onchange="onFilePick(event)" />
        <img id="initThumb" class="img2img-thumb" alt="Ref" />
        <label for="strength" style="margin-top:6px">Edit Strength: <span id="strVal">0.65</span></label>
        <input id="strength" type="range" min="0.20" max="0.95" step="0.05" value="0.65" oninput="document.getElementById('strVal').textContent=parseFloat(this.value).toFixed(2)" style="width:100%" />
      </div>

      <div class="row">
        <div>
          <label for="lora">LoRA Adapter (models/loras/)</label>
          <select id="lora"><option value="">None</option></select>
        </div>
        <div style="max-width:110px">
          <label for="loraStr">Weight: <span id="loraStrVal">1.0</span></label>
          <input id="loraStr" type="range" min="0.1" max="1.5" step="0.1" value="1.0" oninput="document.getElementById('loraStrVal').textContent=parseFloat(this.value).toFixed(1)" style="width:100%" />
        </div>
      </div>

      <label for="neg">Negative Prompt (active when CFG &gt; 1.0)</label>
      <input id="neg" type="text" placeholder="blurry, distorted, extra fingers, watermark" />
      <label class="check"><input id="rgba" type="checkbox" /> Native RGBA transparent PNG</label>
      <button id="go" class="primary" onclick="runGen()">Generate</button>
      <div id="err" class="err"></div>
    </div>

    <div class="card">
      <div id="preview" class="preview"><span style="color:var(--muted);font-size:13px">Output will appear here</span></div>
      <div id="stats" class="stats"></div>
      <div class="gallery-wrap">
        <div class="gallery-title"><span>Recent History</span><button class="ghost" type="button" onclick="loadHistory()">Refresh</button></div>
        <div id="gallery" class="gallery"></div>
      </div>
    </div>
  </div>
</div>
<script>
let INIT_B64 = null;
let INIT_SERVER_FILE = null;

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
function addStyle(txt){
  const el = document.getElementById('prompt');
  const cur = el.value.trim();
  el.value = cur ? (cur.endsWith(',') ? `${cur} ${txt}` : `${cur}, ${txt}`) : txt;
}
function onFilePick(ev){
  const f = ev.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => {
    INIT_B64 = r.result;
    INIT_SERVER_FILE = null;
    const th = document.getElementById('initThumb');
    th.src = INIT_B64; th.style.display = 'block';
  };
  r.readAsDataURL(f);
}
function clearInitImg(){
  INIT_B64 = null; INIT_SERVER_FILE = null;
  document.getElementById('initFile').value = '';
  const th = document.getElementById('initThumb');
  th.src = ''; th.style.display = 'none';
}
function useAsInit(fname){
  INIT_B64 = null; INIT_SERVER_FILE = fname;
  const th = document.getElementById('initThumb');
  th.src = `/api/images/${fname}`; th.style.display = 'block';
}
async function loadInfo(){
  const r = await fetch('/api/info'); const d = await r.json();
  const hw = d.config.hardware;
  document.getElementById('hw').textContent = `${hw.gpu_name} (${hw.vram_total_mb} MiB) · NF4=${d.nf4_ready ? 'ready' : 'off'} · LoRAs=${d.loras.length}`;
  const sel = document.getElementById('preset');
  d.presets.forEach(p => {
    const o = document.createElement('option');
    o.value = p.name;
    o.textContent = `${p.name} — ${p.width}x${p.height}`;
    if (p.name === 'fast') o.selected = true;
    sel.appendChild(o);
  });
  const lsel = document.getElementById('lora');
  d.loras.forEach(name => {
    const o = document.createElement('option');
    o.value = name; o.textContent = name;
    lsel.appendChild(o);
  });
}
async function loadHistory(){
  const r = await fetch('/api/history?limit=12');
  const d = await r.json();
  const g = document.getElementById('gallery');
  g.innerHTML = '';
  (d.items || []).forEach(it => {
    const div = document.createElement('div');
    div.className = 'gitem';
    div.innerHTML = `<img src="/api/images/${it.file}" title="${(it.prompt || '').replace(/"/g,'&quot;')}" onclick="showHistImg('/api/images/${it.file}')" />
      <div class="gact">
        <button class="ghost" type="button" onclick='reuseItem(${JSON.stringify(it).replace(/'/g,"&#39;")})'>Reuse</button>
        <button class="ghost" type="button" onclick="useAsInit('${it.file}')">Edit</button>
      </div>`;
    g.appendChild(div);
  });
}
function showHistImg(url){
  document.getElementById('preview').innerHTML = `<img src="${url}" alt="History image" />`;
}
function reuseItem(it){
  document.getElementById('prompt').value = it.prompt || '';
  if (it.preset) document.getElementById('preset').value = it.preset;
  if (it.precision) document.getElementById('precision').value = it.precision;
  if (it.guidance_scale) {
    document.getElementById('cfg').value = it.guidance_scale;
    document.getElementById('cfgVal').textContent = parseFloat(it.guidance_scale).toFixed(1);
  }
  if (it.seed) {
    document.getElementById('seed').value = it.seed;
  }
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
        negative_prompt: document.getElementById('neg').value || '',
        init_image_b64: INIT_B64,
        init_image_file: INIT_SERVER_FILE,
        strength: parseFloat(document.getElementById('strength').value) || 0.65,
        lora: document.getElementById('lora').value || null,
        lora_strength: parseFloat(document.getElementById('loraStr').value) || 1.0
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
      `Mode: <b>${(d.mode || 't2i').toUpperCase()}</b>`,
      `Denoise: <b>${d.denoise_s}s</b>`,
      `Prec: <b>${d.precision.toUpperCase()}</b>`,
      `Seed: <b>${d.seed}</b>`,
      `VRAM: <b>${d.dit_peak_vram_mb} MiB</b>`,
      `Swap: <b>${d.swap_mb} MiB</b>`
    ].map(x => `<span class="stat">${x}</span>`).join('');
    loadHistory();
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Generate';
  }
}
loadInfo();
loadHistory();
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
    gguf_ready = os.path.exists(os.path.join(DEFAULT_ROOT, "models/arena_dit_base_nf4/dit_blocks_nf4_manifest.json"))
    return {
        "config": cfg.to_dict(),
        "nf4_ready": nf4_ready,
        "gguf_ready": gguf_ready,
        "loras": list_available_loras(DEFAULT_ROOT),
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


@app.get("/api/history")
def api_history(limit: int = 12):
    items = []
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    if os.path.exists(os.path.join(OUT_DIR, os.path.basename(d.get("file", "")))):
                        items.append(d)
                except Exception:
                    continue
    items.reverse()
    return {"items": items[: max(1, min(limit, 50))]}


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if req.precision not in ("nf4", "int8", "gguf_nf4"):
        raise HTTPException(status_code=400, detail="Precision must be 'nf4', 'int8', or 'gguf_nf4'.")
    try:
        auto_config(preset=req.preset, width=req.width, height=req.height, base_dir=DEFAULT_ROOT)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    lora_path = None
    if req.lora:
        safe_lora = os.path.basename(req.lora)
        cand = os.path.join(DEFAULT_ROOT, "models", "loras", safe_lora)
        if not os.path.exists(cand):
            raise HTTPException(status_code=400, detail=f"LoRA not found: {safe_lora}")
        lora_path = cand

    tmp_init = None
    init_path = None
    if req.init_image_b64:
        try:
            raw_b64 = req.init_image_b64.split(",", 1)[-1]
            data = base64.b64decode(raw_b64)
            fd, tmp_init = tempfile.mkstemp(suffix=".png")
            with os.fdopen(fd, "wb") as tf:
                tf.write(data)
            init_path = tmp_init
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid init image: {e}")
    elif req.init_image_file:
        safe_f = os.path.basename(req.init_image_file)
        cand = os.path.join(OUT_DIR, safe_f)
        if not os.path.exists(cand):
            raise HTTPException(status_code=400, detail=f"Reference image not found: {safe_f}")
        init_path = cand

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
                init_image_path=init_path,
                strength=req.strength,
                lora_path=lora_path,
                lora_strength=req.lora_strength,
            )
            _trim_host_ram()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    finally:
        if tmp_init and os.path.exists(tmp_init):
            try:
                os.unlink(tmp_init)
            except Exception:
                pass

    res["image_url"] = f"/api/images/{fname}"
    try:
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "file": fname,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            **res,
        }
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
