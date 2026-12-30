"""Web 工作台 v1:上传/拍照谱面 → 识别 → 表情 MIDI → 表格在线修正 → 重新导出。

运行:
    .venv\\Scripts\\python.exe cli.py serve --port 8765
然后浏览器打开 http://127.0.0.1:8765
"""
import json
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from music21 import converter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cli import PYTHON  # noqa: E402
from omr.recognize import recognize_to_dir  # noqa: E402

RUNS = ROOT / "data" / "web_runs"
RUNS.mkdir(parents=True, exist_ok=True)
MAX_NOTES = 600

app = FastAPI(title="OMR 表情 MIDI 工作台")

HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VisualListen — 乐谱识别工作台</title>
<style>
 body{font-family:system-ui;max-width:960px;margin:24px auto;padding:0 16px;background:#0f1220;color:#e8eaf2}
 h1{font-size:20px} .card{background:#1a1e2e;border-radius:12px;padding:16px;margin:12px 0}
 input[type=file]{color:#9aa3c0} button{background:#4f6ef7;color:#fff;border:0;border-radius:8px;padding:8px 16px;cursor:pointer}
 table{width:100%;border-collapse:collapse;font-size:13px} th,td{border-bottom:1px solid #2a3050;padding:4px 6px;text-align:left}
 input.v{width:56px;background:#242a44;border:1px solid #39406b;color:#e8eaf2;border-radius:4px;padding:2px 4px}
 #status{color:#8fa3ff;font-size:13px} a{color:#6ea8ff}
</style></head><body>
<h1>🎼 OMR 表情 MIDI 工作台(零训练管线)</h1>
<div class="card">
  <input type="file" id="f" accept="image/*" capture="environment">
  <button onclick="go()">识别谱面</button>
  <span id="status"></span>
  <p style="color:#8a90a8;font-size:12px">支持手机拍照(竖拍自动可选);识别 = Audiveris + 表情渲染器。
     表格里可直接改 velocity(1-127)与音高(MIDI 编号),点「导出修正版 MIDI」。</p>
</div>
<div class="card" id="result" style="display:none">
  <p id="links"></p>
  <div style="max-height:420px;overflow:auto"><table id="tbl">
    <tr><th>#</th><th>音名</th><th>MIDI</th><th>onset(拍)</th><th>时值(拍)</th><th>velocity</th></tr>
  </table></div>
  <p><button onclick="exportMidi()">导出修正版 MIDI</button>
     <a id="dl" style="margin-left:12px"></a></p>
</div>
<script>
let rid = null, notes = [];
async function go(){
  const f = document.getElementById('f').files[0];
  if(!f) return alert('先选择一张谱面图片');
  document.getElementById('status').textContent = '识别中(约 30-90 秒)…';
  const fd = new FormData(); fd.append('file', f);
  const r = await fetch('/api/recognize', {method:'POST', body:fd});
  const j = await r.json();
  if(j.error){ document.getElementById('status').textContent = '失败: ' + j.error; return; }
  rid = j.id; notes = j.notes;
  document.getElementById('status').textContent = `完成:${notes.length} 个音符`;
  document.getElementById('links').innerHTML =
    `原始表情 MIDI:<a href="${j.midi}" download>下载</a> · MusicXML:<a href="${j.mxl}" download>下载</a>`;
  const t = document.getElementById('tbl');
  t.innerHTML = '<tr><th>#</th><th>音名</th><th>MIDI</th><th>onset(拍)</th><th>时值(拍)</th><th>velocity</th></tr>';
  notes.forEach((n,i)=>{
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${i}</td><td>${n.name}</td>
      <td><input class="v" id="p${i}" value="${n.pitch}"></td>
      <td>${n.onset}</td><td>${n.dur}</td>
      <td><input class="v" id="v${i}" value="${n.vel}"></td>`;
    t.appendChild(tr);
  });
  document.getElementById('result').style.display = 'block';
}
async function exportMidi(){
  const edits = [];
  notes.forEach((n,i)=>{
    const p = document.getElementById('p'+i).value|0;
    const v = document.getElementById('v'+i).value|0;
    if(p !== n.pitch) edits.push({i, pitch:p});
    if(v !== n.vel) edits.push({i, vel:Math.max(1,Math.min(127,v))});
  });
  document.getElementById('status').textContent = `导出中(${edits.length} 处修改)…`;
  const r = await fetch('/api/export', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({id:rid, edits})});
  const j = await r.json();
  if(j.error){ document.getElementById('status').textContent = '导出失败: '+j.error; return; }
  document.getElementById('status').textContent = '导出完成';
  const a = document.getElementById('dl');
  a.href = j.midi; a.download = 'edited.mid'; a.textContent = '点击下载修正版';
}
</script></body></html>"""


def midi_notes(path: Path):
    f = converter.parse(path).flatten()
    out = []
    for n in f.notes:
        if n.isRest:
            continue
        p = (n.pitches[0] if hasattr(n, "pitches") else n.pitch)  # Chord 取首音高
        out.append({
            "i": len(out),
            "pitch": p.midi if p else 0,
            "name": (n.pitches[0].nameWithOctave if hasattr(n, "pitches") and n.pitches
                     else n.nameWithOctave if n.pitch else "?"),
            "onset": round(float(n.getOffsetInHierarchy(f)), 2),
            "dur": round(float(n.quarterLength), 2),
            "vel": int(n.volume.velocity),
        })
        if len(out) >= MAX_NOTES:
            break
    return out


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...)):
    rid = uuid.uuid4().hex[:8]
    d = RUNS / rid
    (d / "mxl").mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "input.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"):
        ext = ".png"
    inp = d / f"input{ext}"
    inp.write_bytes(await file.read())
    try:
        mxl = recognize_to_dir(inp, d / "mxl")
    except Exception as e:
        return JSONResponse({"error": f"VisualListen 识别失败: {e}"}, status_code=422)
    if mxl is None:
        return JSONResponse({"error": "VisualListen 未产出 MusicXML"}, status_code=422)
    midi = d / "out.mid"
    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "expressive_midi.py"),
                    "--input", str(mxl), "--out", str(midi)],
                   capture_output=True, timeout=600)
    if not midi.is_file():
        return JSONResponse({"error": "MIDI 导出失败"}, status_code=500)
    # 第三层:查询语义 manifest.json(全量信息清单)
    manifest = None
    try:
        from omr.inventory import inventory
        from omr.text import parse_header
        info = inventory(mxl)
        info["score_info"] = parse_header(mxl, extra_text=None)
        (d / "manifest.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest = f"/api/file/{rid}/manifest"
    except Exception:
        pass
    return {"id": rid, "notes": midi_notes(midi),
            "midi": f"/api/file/{rid}/midi", "mxl": f"/api/file/{rid}/mxl",
            "manifest": manifest}


@app.post("/api/export")
async def export(data: dict):
    rid = data.get("id", "")
    edits = data.get("edits", [])
    d = RUNS / rid
    mxl = sorted((d / "mxl").glob("*.mxl"))
    if not mxl:
        return JSONResponse({"error": "找不到识别结果"}, status_code=404)
    score = converter.parse(mxl[0])
    flat = score.flatten()
    notes = [n for n in flat.notes if not n.isRest][:MAX_NOTES]
    for e in edits:
        i = int(e["i"])
        if i >= len(notes):
            continue
        if "pitch" in e and notes[i].pitch:
            notes[i].pitch.midi = int(e["pitch"])
        if "vel" in e:
            notes[i].volume.velocity = max(1, min(127, int(e["vel"])))
            notes[i].volume.velocityIsRelative = False
    out = d / "edited.mid"
    score.write("midi", out)
    return {"midi": f"/api/file/{rid}/edited"}


@app.get("/api/file/{rid}/{kind}")
def get_file(rid: str, kind: str):
    d = RUNS / rid
    if kind == "midi":
        return FileResponse(d / "out.mid", filename="expressive.mid")
    if kind == "manifest":
        return FileResponse(d / "manifest.json", filename="manifest.json")
    if kind == "edited":
        return FileResponse(d / "edited.mid", filename="edited.mid")
    if kind == "mxl":
        mxl = sorted((d / "mxl").glob("*.mxl"))
        return FileResponse(mxl[0], filename="recognized.mxl") if mxl \
            else JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse({"error": "unknown kind"}, status_code=404)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)
