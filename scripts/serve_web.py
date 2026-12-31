"""DelightOMR Studio — 本地可视化五线谱识别工作台后端。

功能:
- 拖拽 PDF / 高清图片 → 矢量 PDF 双通道 / 两级 1024px 检测 → MusicXML
- 左栏原谱 + 交互检测框透视；右栏 Verovio 矢量五线谱 SVG / MusicXML 源码 / 音符清单
- 内置 Web Audio 试听 + 一键导出 MusicXML / SVG / MIDI / Manifest JSON
- 懒加载缓存 YOLO 模型，避免每次上传重复读盘

运行:
    .venv\\Scripts\\python.exe cli.py serve --port 8765
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import json
import random
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.io import imread_gray, load_verovio_data, make_toolkit  # noqa: E402
from omr.recognize import DEFAULT_STAGE1_PT, DEFAULT_STAGE2_PT  # noqa: E402

UI_PATH = Path(__file__).resolve().parent / "studio_ui.html"
RUNS = ROOT / "data" / "web_runs"
RUNS.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR = ROOT / "data" / "web_feedback"
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
DEMO_DIR = ROOT / "data" / "eval_set" / "clean120"
MANIFEST_V3 = Path(rstr(DATA_ROOT / r"dataset_v3\manifest_master.jsonl"))

_FT_CACHE: list[dict] | None = None
_FT_BY_ID: dict[str, dict] = {}

_RID_RE = re.compile(r"^[a-f0-9]{8}$")
_ALLOWED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_MAX_NOTES = 2000

DEFAULT_V2_PT = ROOT / "data" / "runs" / "delightomr_v2_pro_robust_best.pt"
DEFAULT_V2_VOCAB = Path(rstr(DATA_ROOT / r"delightomr_v2\vocab.json"))
DEFAULT_V25_PT = ROOT / "data" / "runs" / "delightomr_v25_grand_best.pt"
DEFAULT_V25_VOCAB = Path(rstr(DATA_ROOT / r"delightomr_v25_grand\vocab.json"))
DEFAULT_BEAM_OBB_PT = ROOT / "data" / "runs" / "delightomr_beam_obb_best.pt"

_MODEL_LOCK = threading.Lock()
_MODELS: dict = {
    "full": None, "tile": None, "loaded_at": None,
    "v2": None, "v2_vocab": None, "v2_dev": None,
    "v25": None, "v25_vocab": None, "v25_dev": None,
    "beam_obb": None,
}

app = FastAPI(title="DelightOMR Studio")


def _get_models():
    """在 `_MODEL_LOCK` 保护下懒加载并复用两级 YOLO 模型。"""
    if _MODELS["full"] is None or _MODELS["tile"] is None:
        from ultralytics import YOLO
        _MODELS["full"] = YOLO(str(DEFAULT_STAGE1_PT))
        _MODELS["tile"] = YOLO(str(DEFAULT_STAGE2_PT))
        _MODELS["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return _MODELS["full"], _MODELS["tile"]


def _get_v2():
    """懒加载 DelightOMR v2-Pro-Robust 序列模型（仅在选择 v2 / hybrid 时占用显存）。"""
    if _MODELS["v2"] is None:
        from omr.v2_infer import load_v2_bundle
        if not DEFAULT_V2_PT.is_file() or not DEFAULT_V2_VOCAB.is_file():
            return None, None, None
        m, v, dev = load_v2_bundle(DEFAULT_V2_PT, DEFAULT_V2_VOCAB)
        _MODELS["v2"] = m
        _MODELS["v2_vocab"] = v
        _MODELS["v2_dev"] = dev
    return _MODELS["v2"], _MODELS["v2_vocab"], _MODELS["v2_dev"]


def _get_v25():
    """懒加载 DelightOMR v2.5 大谱表左右手联合模型。"""
    if _MODELS["v25"] is None:
        from omr.v25_infer import load_v25_bundle
        if not DEFAULT_V25_PT.is_file() or not DEFAULT_V25_VOCAB.is_file():
            return None, None, None
        m, v, dev = load_v25_bundle(DEFAULT_V25_PT, DEFAULT_V25_VOCAB)
        _MODELS["v25"] = m
        _MODELS["v25_vocab"] = v
        _MODELS["v25_dev"] = dev
    return _MODELS["v25"], _MODELS["v25_vocab"], _MODELS["v25_dev"]


def _get_beam_obb():
    """懒加载 DelightOMR YOLOv8s-OBB 平行四边形符杠检测器。"""
    if _MODELS["beam_obb"] is None:
        if not DEFAULT_BEAM_OBB_PT.is_file():
            return None
        from ultralytics import YOLO
        _MODELS["beam_obb"] = YOLO(str(DEFAULT_BEAM_OBB_PT))
    return _MODELS["beam_obb"]


def _gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "CPU"


def _save_png(path: Path, gray) -> None:
    ok, buf = cv2.imencode(".png", gray)
    if ok:
        path.write_bytes(buf.tobytes())


def _extract_notes(score, max_notes: int = _MAX_NOTES) -> list[dict]:
    """直接从重建后的 music21 Score 提取可试听音符列表。

    - 所有声部强制共享同一小节起始拍位，防止个别未满拍小节导致左右手错位；
    - 倚音按真实乐理规则分配试听时值（不改写 MusicXML 记谱时值）：
      * 短倚音（slash=True）：压碎极短 `min(0.12, 0.20*princ_dur)`，优先抢在拍点前带出；
      * 长倚音（slash=False）：按主音借拍（附点主音借 `2/3`，单纯主音借 `1/2`）；
      * 复/滑倚音（连续 >=2 个）：快速均分滑向主音；
      * 后倚音（无同拍主音）：贴在尾端 `0.10` 拍带出。
    """
    notes: list[dict] = []
    try:
        meas_start: dict[int, float] = {}
        for part in score.parts:
            for m in part.getElementsByClass("Measure"):
                mnum = int(m.number) if m.number is not None else 0
                meas_start[mnum] = max(meas_start.get(mnum, 0.0), float(m.offset))

        for pi, part in enumerate(score.parts):
            pname = f"P{pi + 1}"
            active_ties: dict[tuple[str, int], dict] = {}
            for m in part.getElementsByClass("Measure"):
                mnum = int(m.number) if m.number is not None else 0
                m_off = meas_start.get(mnum, float(m.offset))
                meas_items = []
                grace_groups: dict[float, list[tuple[int, str, int, bool]]] = {}
                for el in m.recurse().notes:
                    if el.isRest:
                        continue
                    onset = round(m_off + float(el.getOffsetInHierarchy(m)), 3)
                    vel = int(getattr(el.volume, "velocity", None) or 72)
                    if getattr(el.duration, "isGrace", False):
                        is_slash = bool(getattr(el.duration, "slash", False))
                        if el.isChord:
                            for sub_n in el.notes:
                                grace_groups.setdefault(onset, []).append(
                                    (int(sub_n.pitch.midi), sub_n.pitch.nameWithOctave, vel, is_slash)
                                )
                        elif el.pitch:
                            grace_groups.setdefault(onset, []).append(
                                (int(el.pitch.midi), el.pitch.nameWithOctave, vel, is_slash)
                            )
                        continue
                    dur = round(float(el.quarterLength), 3)
                    dots = int(getattr(el.duration, "dots", 0) or 0)
                    if el.isChord:
                        for sub_n in el.notes:
                            t_obj = sub_n.tie or el.tie
                            tt = getattr(t_obj, "type", None)
                            meas_items.append([onset, int(sub_n.pitch.midi), sub_n.pitch.nameWithOctave, dur, vel, tt, dots])
                    elif el.pitch:
                        tt = getattr(el.tie, "type", None)
                        meas_items.append([onset, int(el.pitch.midi), el.pitch.nameWithOctave, dur, vel, tt, dots])

                # Apply authentic grace-note playback scheduling
                grace_out: list[tuple[float, int, str, float, int]] = []
                for g_onset, g_list in sorted(grace_groups.items()):
                    princ_idxs = [idx for idx, it in enumerate(meas_items) if abs(it[0] - g_onset) <= 0.015]
                    if not princ_idxs:
                        # Trailing grace (后倚音): crisp 0.10-beat ornament at tail
                        step = 0.10
                        k = len(g_list)
                        start_t = max(0.0, g_onset - step * k)
                        for gi, (gm, gname, gvel, _gs) in enumerate(g_list):
                            grace_out.append((round(start_t + gi * step, 3), gm, gname, step, gvel))
                        continue

                    princ_dur = max(0.05, min(meas_items[idx][3] for idx in princ_idxs))
                    princ_dots = max(meas_items[idx][6] for idx in princ_idxs)
                    k = len(g_list)
                    if k >= 2:
                        # Multi-grace / glissando grace (复倚音/滑倚音): fast even run gliding into principal
                        step = round(max(0.04, min(0.10, (0.35 * princ_dur) / float(k))), 3)
                        tot_g = round(step * k, 3)
                        if g_onset >= tot_g:
                            start_t = g_onset - tot_g
                            for gi, (gm, gname, gvel, _gs) in enumerate(g_list):
                                grace_out.append((round(start_t + gi * step, 3), gm, gname, step, gvel))
                        else:
                            for gi, (gm, gname, gvel, _gs) in enumerate(g_list):
                                grace_out.append((round(g_onset + gi * step, 3), gm, gname, step, gvel))
                            for idx in princ_idxs:
                                meas_items[idx][0] = round(meas_items[idx][0] + tot_g, 3)
                                meas_items[idx][3] = round(max(0.05, meas_items[idx][3] - tot_g), 3)
                    else:
                        gm, gname, gvel, is_slash = g_list[0]
                        if is_slash:
                            # Single Acciaccatura (短倚音): crisp crushed ornament before beat
                            g_dur = round(max(0.04, min(0.12, 0.20 * princ_dur)), 3)
                            if g_onset >= g_dur:
                                grace_out.append((round(g_onset - g_dur, 3), gm, gname, g_dur, gvel))
                            else:
                                grace_out.append((round(g_onset, 3), gm, gname, g_dur, gvel))
                                for idx in princ_idxs:
                                    meas_items[idx][0] = round(meas_items[idx][0] + g_dur, 3)
                                    meas_items[idx][3] = round(max(0.05, meas_items[idx][3] - g_dur), 3)
                        else:
                            # Single Appoggiatura (长倚音): steals 2/3 of dotted or 1/2 of undotted principal
                            frac = (2.0 / 3.0) if princ_dots > 0 else 0.5
                            g_dur = round(max(0.05, princ_dur * frac), 3)
                            grace_out.append((round(g_onset, 3), gm, gname, g_dur, gvel))
                            for idx in princ_idxs:
                                meas_items[idx][0] = round(meas_items[idx][0] + g_dur, 3)
                                meas_items[idx][3] = round(max(0.05, meas_items[idx][3] - g_dur), 3)

                meas_items.sort(key=lambda t: (t[0], t[1]))
                for onset, midi, name, dur, vel, tt, _dots in meas_items:
                    tkey = (pname, midi)
                    if tt in ("stop", "continue") and tkey in active_ties:
                        active_ties[tkey]["dur"] = round(active_ties[tkey]["dur"] + dur, 3)
                        if tt == "stop":
                            del active_ties[tkey]
                        continue
                    n_dict = {
                        "onset": onset,
                        "dur": dur,
                        "midi": midi,
                        "name": name,
                        "part": pname,
                        "measure": mnum,
                        "vel": vel,
                    }
                    notes.append(n_dict)
                    if tt == "start":
                        active_ties[tkey] = n_dict

                for g_on, gm, gname, g_dur, gvel in grace_out:
                    notes.append({
                        "onset": g_on,
                        "dur": g_dur,
                        "midi": gm,
                        "name": gname,
                        "part": pname,
                        "measure": mnum,
                        "vel": gvel,
                        "grace": True,
                    })
        notes.sort(key=lambda x: (x["onset"], x["midi"]))
    except Exception:
        return []
    return notes[:max_notes]


def _serialize_vector_hints(vh: dict | None) -> tuple[bool, list, list]:
    if not vh or not vh.get("is_vector"):
        return False, [], []
    staves_out = []
    for s in vh.get("staves", []):
        if isinstance(s, dict):
            staves_out.append({
                k: round(float(v), 1)
                for k, v in s.items()
                if k in ("x1", "y1", "x2", "y2") and isinstance(v, (int, float))
            })
        elif isinstance(s, (list, tuple)) and len(s) >= 2:
            staves_out.append({"y1": round(float(s[0]), 1), "y2": round(float(s[-1]), 1)})
    barlines_out = []
    for b in vh.get("barlines", []):
        if isinstance(b, dict):
            barlines_out.append({
                k: round(float(v), 1)
                for k, v in b.items()
                if k in ("x", "x1", "y1", "x2", "y2") and isinstance(v, (int, float))
            })
        elif isinstance(b, (int, float)):
            barlines_out.append({"x": round(float(b), 1)})
    return True, staves_out, barlines_out


def _process_input(
    inp: Path,
    orig_name: str,
    dpi: int = 300,
    max_pages: int = 3,
    stage2_imgsz: int = 1024,
    ref_id: str | None = None,
    engine: str = "hybrid",
) -> dict:
    from music21 import layout as m21layout, stream as m21stream
    from omr.reconstruct import reconstruct_score, write_musicxml_safe
    from omr.two_stage import detect_two_stage

    engine = str(engine or "hybrid").lower()
    if engine not in ("v1", "v2", "hybrid"):
        engine = "hybrid"

    t0 = time.time()
    dpi = max(120, min(400, int(dpi)))
    max_pages = max(0, int(max_pages))
    stage2_imgsz = 768 if int(stage2_imgsz) <= 800 else 1024

    rid = uuid.uuid4().hex[:8]
    d = RUNS / rid
    (d / "pages").mkdir(parents=True, exist_ok=True)
    (d / "svg").mkdir(parents=True, exist_ok=True)

    # 1. 读取 PDF (矢量双通道) 或位图
    total_pdf_pages = 1
    if inp.suffix.lower() == ".pdf":
        from omr.vector_pdf import extract_pdf_pages_with_vectors
        all_pages = extract_pdf_pages_with_vectors(inp, dpi=dpi)
        if not all_pages:
            raise ValueError("PDF 无有效页面")
        total_pdf_pages = len(all_pages)
        pages = all_pages[:max_pages] if max_pages > 0 else all_pages
    else:
        gray = imread_gray(inp)
        if gray is None:
            raise ValueError(f"无法读取图像: {orig_name}")
        pages = [{
            "page_num": 1,
            "gray": gray,
            "vector_hints": {"is_vector": False, "staves": [], "barlines": []},
        }]

    # 2. 两级检测 + 逐页重建并跨页同步小节拍位合并（加锁防并发占用 8GB VRAM）
    merged_parts: list[m21stream.Part] = []
    single_page_score = None
    prev_state = None
    page_beat_offset = 0.0
    total_dets = 0
    total_measures = 0
    total_dyns = 0
    total_hps = 0
    vector_pages = 0

    with _MODEL_LOCK:
        full_model, tile_model = _get_models()
        for pg_idx, pg in enumerate(pages):
            pno = pg_idx + 1
            gray = pg["gray"]
            H, W = gray.shape[:2]
            vh = pg.get("vector_hints") or {"is_vector": False, "staves": [], "barlines": []}
            _save_png(d / "pages" / f"orig_p{pno}.png", gray)

            dets = detect_two_stage(
                gray,
                full_model,
                tile_model,
                stage1_imgsz=640,
                stage2_imgsz=stage2_imgsz,
                conf=0.25,
                dyn_conf=0.12,
            )
            total_dets += len(dets)
            is_vec, v_staves, v_barlines = _serialize_vector_hints(vh)
            if is_vec:
                vector_pages += 1

            compact_dets = [
                {
                    "x1": round(float(b["x1"]), 1),
                    "y1": round(float(b["y1"]), 1),
                    "x2": round(float(b["x2"]), 1),
                    "y2": round(float(b["y2"]), 1),
                    "cls": str(b.get("cls", "")),
                    "conf": round(float(b.get("conf", 0.0)), 3),
                }
                for b in dets
            ]
            beam_polys = None
            obb_m = _get_beam_obb()
            if obb_m is not None:
                from omr.beam_obb import detect_beams_obb
                staff_boxes = [b for b in dets if b.get("cls") == "staff"]
                beam_polys = detect_beams_obb(gray, staff_boxes, obb_m, imgsz=1024, conf=0.30)

            compact_beams = [
                {
                    "cls": str(bp.get("cls", "beam_full")),
                    "x1": round(float(bp["x1"]), 1),
                    "y1": round(float(bp["y1"]), 1),
                    "x2": round(float(bp["x2"]), 1),
                    "y2": round(float(bp["y2"]), 1),
                    "thickness": round(float(bp.get("thickness", 0.0)), 1),
                    "slope": round(float(bp.get("slope", 0.0)), 4),
                    "conf": round(float(bp.get("conf", 0.0)), 3),
                }
                for bp in (beam_polys or [])
            ]
            (d / "pages" / f"dets_p{pno}.json").write_text(
                json.dumps({
                    "width": int(W),
                    "height": int(H),
                    "is_vector": is_vec,
                    "vector_staves": v_staves,
                    "vector_barlines": v_barlines,
                    "dets": compact_dets,
                    "beam_polys": compact_beams,
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            used_engine = engine
            if engine == "hybrid":
                v25_m, v25_v, v25_dev = _get_v25()
                v2_m, v2_v, v2_dev = _get_v2()
                if v25_m is not None:
                    from omr.v25_infer import reconstruct_score_v25_hybrid
                    sc, diag = reconstruct_score_v25_hybrid(
                        gray, dets, v25_m, v25_v, v25_dev,
                        initial_state=prev_state,
                        beam_size=1,
                        beam_polys=beam_polys,
                        v2_model=v2_m,
                        v2_vocab=v2_v,
                        soft_beat_mode=False,
                        beat_gate="strict",
                    )
                    used_engine = "hybrid_v25_beam" if beam_polys is not None else "hybrid_v25"
                elif v2_m is not None:
                    from omr.v2_infer import reconstruct_score_hybrid
                    sc, diag = reconstruct_score_hybrid(
                        gray, dets, v2_m, v2_v, v2_dev,
                        initial_state=prev_state, beam_size=3, beam_polys=beam_polys,
                    )
                else:
                    used_engine = "v1"
                    sc, diag = reconstruct_score(
                        gray, dets, initial_state=prev_state, vector_hints=vh, beam_polys=beam_polys,
                    )
            elif engine == "v2":
                v2_m, v2_v, v2_dev = _get_v2()
                if v2_m is not None:
                    from omr.v2_infer import reconstruct_score_v2
                    sc, diag = reconstruct_score_v2(gray, dets, v2_m, v2_v, v2_dev, initial_state=prev_state, beam_size=3)
                else:
                    used_engine = "v1"
                    sc, diag = reconstruct_score(
                        gray, dets, initial_state=prev_state, vector_hints=vh, beam_polys=beam_polys,
                    )
            else:
                sc, diag = reconstruct_score(
                    gray, dets, initial_state=prev_state, vector_hints=vh, beam_polys=beam_polys,
                )
            prev_state = diag.get("final_state")
            total_measures += int(diag.get("measures", 0))
            total_dyns += int(diag.get("dynamics", 0))
            total_hps += int(diag.get("hairpins", 0))

            if len(pages) == 1:
                single_page_score = sc
                continue

            sc_parts = list(sc.parts)
            while len(merged_parts) < len(sc_parts):
                np_part = m21stream.Part(id=f"P{len(merged_parts) + 1}")
                np_part.partName = f"Staff {len(merged_parts) + 1}"
                merged_parts.append(np_part)
            part_ms = [list(p.getElementsByClass(m21stream.Measure)) for p in sc_parts]
            n_ms_page = max((len(ms) for ms in part_ms), default=0)
            meas_starts = [
                max((float(ms[mi].offset) for ms in part_ms if mi < len(ms)), default=0.0)
                for mi in range(n_ms_page)
            ]
            offset_m = max((len(list(mp.getElementsByClass(m21stream.Measure))) for mp in merged_parts), default=0)
            for pi, ms in enumerate(part_ms):
                for mi, m in enumerate(ms):
                    if pi == 0 and pg_idx > 0 and mi == 0:
                        m.insert(0.0, m21layout.PageLayout(isNew=True))
                    m.number = offset_m + (m.number or (mi + 1))
                    merged_parts[pi].insert(page_beat_offset + meas_starts[mi], m)
            page_span = max((float(p.highestTime) for p in sc_parts), default=0.0)
            page_beat_offset += page_span

    if single_page_score is not None:
        merged = single_page_score
        n_parts_out = len(list(merged.parts))
    else:
        merged = m21stream.Score()
        for p in merged_parts:
            merged.insert(0, p)
        n_parts_out = len(merged_parts)

    # 3. 写标准 MusicXML (安全保留全部连符柄 <beam>)
    mxl_path = write_musicxml_safe(merged, d / "recognized.musicxml")

    # 4. Verovio 矢量五线谱 SVG 渲染（优先按原谱分行 breaks=encoded）
    svg_pages = 0
    try:
        tk = make_toolkit(scale=42)
        tk.setOptions({
            "pageWidth": 2100,
            "pageHeight": 2970,
            "adjustPageHeight": True,
            "breaks": "encoded",
            "footer": "none",
            "header": "none",
        })
        if load_verovio_data(tk, mxl_path):
            svg_pages = int(tk.getPageCount())
            if svg_pages == 0:
                tk.setOptions({"breaks": "auto"})
                load_verovio_data(tk, mxl_path)
                svg_pages = int(tk.getPageCount())
            for p in range(1, svg_pages + 1):
                svg = tk.renderToSVG(p)
                if svg:
                    (d / "svg" / f"score_p{p}.svg").write_text(svg, encoding="utf-8")
    except Exception as e:
        print(f"[WARN] Verovio render failed for {rid}: {e}", flush=True)

    # 5. 导出 MIDI（失败不阻断可视化返回）
    has_midi = False
    try:
        midi_path = d / "out.mid"
        merged.write("midi", midi_path)
        has_midi = midi_path.is_file()
    except Exception:
        has_midi = False

    # 6. 提取可试听音符 & Manifest
    notes = _extract_notes(merged)
    has_manifest = False
    try:
        from omr.inventory import inventory
        from omr.text import parse_header
        info = inventory(mxl_path)
        info["score_info"] = parse_header(mxl_path, extra_text=None)
        (d / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        has_manifest = True
    except Exception:
        has_manifest = False

    result = {
        "id": rid,
        "ref_id": ref_id,
        "filename": orig_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "dpi": dpi,
        "stage2_imgsz": stage2_imgsz,
        "engine": used_engine if pages else engine,
        "input_pages": len(pages),
        "total_pdf_pages": total_pdf_pages,
        "vector_pages": vector_pages,
        "svg_pages": svg_pages,
        "total_dets": total_dets,
        "notes_count": len(notes),
        "measures": total_measures,
        "parts": n_parts_out,
        "dynamics": total_dyns,
        "hairpins": total_hps,
        "has_midi": has_midi,
        "has_manifest": has_manifest,
        "urls": {
            "mxl": f"/api/file/{rid}/mxl",
            "midi": f"/api/file/{rid}/midi",
            "manifest": f"/api/file/{rid}/manifest",
        },
        "notes": notes,
    }
    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def _validate_rid(rid: str) -> Path | None:
    if not _RID_RE.match(rid):
        return None
    d = RUNS / rid
    return d if d.is_dir() else None


def _load_forever_test_index() -> list[dict]:
    """只读加载 dataset_v3 永久隔离测试集索引，用于随机人工抽检。"""
    global _FT_CACHE, _FT_BY_ID
    if _FT_CACHE is not None:
        return _FT_CACHE
    out: list[dict] = []
    if MANIFEST_V3.is_file():
        try:
            for ln in MANIFEST_V3.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                m = json.loads(ln)
                if m.get("split") != "forever_test":
                    continue
                pages = m.get("pages") or []
                if not pages:
                    continue
                pid = str(m.get("piece_id", ""))
                st = str(m.get("stratum", "other"))
                rec = {"piece_id": pid, "stratum": st, "pages": pages}
                out.append(rec)
                _FT_BY_ID[pid] = rec
        except Exception:
            out = []
    _FT_CACHE = out
    return _FT_CACHE


def _stratum_label(st: str) -> str:
    if st.startswith("asap:"):
        return f"{st.split(':', 1)[1]} · ASAP 钢琴"
    if st == "openscore":
        return "艺术歌曲 · 声乐+钢琴"
    if "chorales" in st:
        return "巴赫 · 四声部众赞歌"
    if "quartet" in st:
        return st.replace("kern:", "").replace("humdrum-", "") + " · 弦乐四重奏"
    if st.startswith("kern:"):
        return st.split(":", 1)[1].replace("humdrum-", "")
    if st == "doremi":
        return "DoReMi 混合乐谱"
    return st


def _list_demos(shuffle: bool = True, n: int = 6) -> list[dict]:
    out: list[dict] = []
    ft = _load_forever_test_index()
    # 1. 置顶 2 首干净经典的未见过钢琴测试谱（替代原第 1 位 Goldberg 16）
    pinned_specs = [
        ("asap_0199", "莫扎特 · 土耳其进行曲 K. 331（钢琴）"),
        ("krn_1309", "莫扎特 · C大调奏鸣曲 K. 545（钢琴）"),
    ]
    pinned_ids: set[str] = set()
    for pid, label in pinned_specs:
        rec = _FT_BY_ID.get(pid)
        if not rec or not rec.get("pages"):
            continue
        pg_path = Path(rec["pages"][0])
        if not pg_path.is_file():
            continue
        out.append({
            "source": "forever_test",
            "name": pg_path.name,
            "label": label,
            "ref_id": f"{pid}-p1",
            "piece_id": pid,
            "page": 1,
        })
        pinned_ids.add(pid)

    # 非随机模式下补充其余 clean120 示例（不再把 Goldberg 16 放第 1 位）
    if not shuffle and DEMO_DIR.is_dir() and len(out) < n:
        files = sorted(p for p in DEMO_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        preferred = [
            ("Mikrokosmos 144", "巴托克 · 小宇宙 144（钢琴）", "clean120:Mikrokosmos144-p1"),
            ("Solo Violin Sonata", "巴托克 · 无伴奏小提琴奏鸣曲（单行）", "clean120:SoloViolin-p1"),
            ("accidentals - Full score", "临时升降号密集谱例", "clean120:Accidentals-p1"),
        ]
        used = set()
        for key, label, rid in preferred:
            if len(out) >= n:
                break
            for p in files:
                if key in p.name and "-p1.png" in p.name and p.name not in used:
                    out.append({
                        "source": "clean120",
                        "name": p.name,
                        "label": label,
                        "ref_id": rid,
                        "piece_id": p.stem,
                        "page": 1,
                    })
                    used.add(p.name)
                    break

    # 2. 从 forever_test 分层随机抽取未见过测试谱（排除已置顶曲目，附带稳定可复制 #piece_id-pX）
    ft_pool = [rec for rec in ft if rec.get("piece_id") not in pinned_ids]
    if ft_pool and len(out) < n:
        rng = random.Random() if shuffle else random.Random(2026)
        buckets: dict[str, list[dict]] = {}
        for rec in ft_pool:
            st = rec["stratum"]
            grp = (
                "piano" if (st.startswith("asap:") or "chopin" in st or "beethoven-piano" in st or "mozart-piano" in st or "wtc" in st)
                else "quartet" if "quartet" in st
                else "vocal" if st == "openscore"
                else "chorale" if "chorales" in st
                else "other"
            )
            buckets.setdefault(grp, []).append(rec)
        need = n - len(out)
        picks: list[dict] = []
        used_picks: set[str] = set()
        grp_order = ["piano", "quartet", "vocal", "chorale", "other"]
        rng.shuffle(grp_order)
        for g in grp_order:
            arr = buckets.get(g) or []
            if arr and len(picks) < need:
                cand = rng.choice(arr)
                if cand["piece_id"] not in used_picks:
                    picks.append(cand)
                    used_picks.add(cand["piece_id"])
        while len(picks) < need and ft_pool:
            cand = rng.choice(ft_pool)
            if cand["piece_id"] not in used_picks:
                picks.append(cand)
                used_picks.add(cand["piece_id"])
        for rec in picks:
            pno = 1
            pg_path = Path(rec["pages"][0])
            if not pg_path.is_file():
                continue
            ref_id = f"{rec['piece_id']}-p{pno}"
            out.append({
                "source": "forever_test",
                "name": pg_path.name,
                "label": _stratum_label(rec["stratum"]),
                "ref_id": ref_id,
                "piece_id": rec["piece_id"],
                "page": pno,
            })
    return out[:n]


@app.get("/")
def index():
    return HTMLResponse(
        UI_PATH.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/status")
def api_status():
    def _info(p: Path):
        return {
            "name": p.name,
            "size_mb": round(p.stat().st_size / 1e6, 1) if p.is_file() else 0,
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)) if p.is_file() else "",
        }
    return {
        "gpu": _gpu_name(),
        "warm": _MODELS["full"] is not None and _MODELS["tile"] is not None,
        "loaded_at": _MODELS["loaded_at"],
        "stage1": _info(DEFAULT_STAGE1_PT),
        "stage2": _info(DEFAULT_STAGE2_PT),
        "v2": _info(DEFAULT_V2_PT),
        "v25": _info(DEFAULT_V25_PT),
        "beam_obb": _info(DEFAULT_BEAM_OBB_PT),
        "default_engine": "hybrid" if (DEFAULT_V25_PT.is_file() or DEFAULT_V2_PT.is_file()) else "v1",
    }


@app.get("/api/demos")
def api_demos(shuffle: int = 1, n: int = 6):
    return _list_demos(shuffle=bool(shuffle), n=max(2, min(12, int(n))))


@app.post("/api/demo")
def api_demo(data: dict):
    source = str(data.get("source", "clean120"))
    stage2_imgsz = int(data.get("stage2_imgsz", 1024))
    engine = str(data.get("engine", "hybrid"))
    ref_id = data.get("ref_id")
    if source == "forever_test":
        _load_forever_test_index()
        pid = str(data.get("piece_id", ""))
        pno = max(1, int(data.get("page", 1)))
        rec = _FT_BY_ID.get(pid)
        if not rec or pno > len(rec["pages"]):
            return JSONResponse({"error": f"找不到测试集谱面: {pid}-p{pno}"}, status_code=404)
        target = Path(rec["pages"][pno - 1])
        if not target.is_file():
            return JSONResponse({"error": f"测试集图像不存在: {target.name}"}, status_code=404)
        ref_id = f"{pid}-p{pno}"
        orig_name = f"#{ref_id} ({_stratum_label(rec['stratum'])})"
    else:
        name = Path(str(data.get("name", ""))).name
        target = DEMO_DIR / name
        if not target.is_file():
            return JSONResponse({"error": f"找不到示例文件: {name}"}, status_code=404)
        ref_id = str(ref_id) if ref_id else f"clean120:{target.stem}"
        orig_name = name
    try:
        return _process_input(
            target,
            orig_name=orig_name,
            dpi=300,
            max_pages=1,
            stage2_imgsz=stage2_imgsz,
            ref_id=ref_id,
            engine=engine,
        )
    except Exception as e:
        return JSONResponse({"error": f"识别失败: {e}"}, status_code=500)


@app.post("/api/recognize")
async def api_recognize(
    file: UploadFile = File(...),
    dpi: int = Form(300),
    max_pages: int = Form(3),
    stage2_imgsz: int = Form(1024),
    engine: str = Form("hybrid"),
):
    orig_name = file.filename or "score.pdf"
    ext = Path(orig_name).suffix.lower()
    if ext not in _ALLOWED_EXTS:
        return JSONResponse({"error": f"不支持的文件格式: {ext}（仅支持 PDF / PNG / JPG / TIFF）"}, status_code=400)
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "上传文件为空"}, status_code=400)
    tmp_dir = RUNS / "_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inp = tmp_dir / f"{uuid.uuid4().hex[:8]}{ext}"
    inp.write_bytes(raw)
    try:
        return _process_input(inp, orig_name=orig_name, dpi=dpi, max_pages=max_pages, stage2_imgsz=stage2_imgsz, engine=engine)
    except Exception as e:
        return JSONResponse({"error": f"识别失败: {e}"}, status_code=500)
    finally:
        try:
            inp.unlink(missing_ok=True)
        except OSError:
            pass


@app.get("/api/history")
def api_history():
    items = []
    for p in RUNS.glob("*/result.json"):
        rid = p.parent.name
        if not _RID_RE.match(rid):
            continue
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "id": rid,
                "filename": j.get("filename", rid),
                "created_at": j.get("created_at", ""),
                "notes_count": j.get("notes_count", 0),
                "elapsed_s": j.get("elapsed_s", 0),
            })
        except Exception:
            continue
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return items[:20]


@app.get("/api/result/{rid}")
def api_result(rid: str):
    d = _validate_rid(rid)
    if d is None or not (d / "result.json").is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return json.loads((d / "result.json").read_text(encoding="utf-8"))


def _crop_with_red_box(
    img_bgr,
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    pad_frac: float = 0.20,
    color_bgr: tuple[int, int, int] = (40, 40, 235),
):
    """按归一化后的像素框裁图（带上下文留白），返回 (带框图, 原始净图)。"""
    import numpy as np

    H, W = img_bgr.shape[:2]
    bw = max(8, bx2 - bx1)
    bh = max(8, by2 - by1)
    px = max(24, int(round(bw * pad_frac)))
    py = max(24, int(round(bh * pad_frac)))
    cx1, cy1 = max(0, bx1 - px), max(0, by1 - py)
    cx2, cy2 = min(W, bx2 + px), min(H, by2 + py)
    raw_crop = img_bgr[cy1:cy2, cx1:cx2].copy()
    if raw_crop.size == 0:
        raw_crop = np.full((64, 64, 3), 255, dtype=np.uint8)
        return raw_crop.copy(), raw_crop
    boxed = raw_crop.copy()
    cv2.rectangle(
        boxed,
        (max(0, bx1 - cx1), max(0, by1 - cy1)),
        (min(boxed.shape[1] - 1, bx2 - cx1), min(boxed.shape[0] - 1, by2 - cy1)),
        color_bgr,
        2,
    )
    return boxed, raw_crop


def _stitch_side_by_side(
    left_bgr,
    right_bgr,
    left_label: str = "ORIGINAL (Expected)",
    right_label: str = "RENDERED (Error)",
    max_h: int = 420,
):
    """将原谱样式与渲染错误左右拼接为对照图（带标题栏与分隔线）。"""
    import numpy as np

    lh, lw = left_bgr.shape[:2]
    rh, rw = right_bgr.shape[:2]
    target_h = max(80, min(max_h, max(lh, rh)))
    new_lw = max(40, int(round(lw * (target_h / float(max(1, lh))))))
    new_rw = max(40, int(round(rw * (target_h / float(max(1, rh))))))
    l_rs = cv2.resize(left_bgr, (new_lw, target_h), interpolation=cv2.INTER_AREA if target_h < lh else cv2.INTER_LINEAR)
    r_rs = cv2.resize(right_bgr, (new_rw, target_h), interpolation=cv2.INTER_AREA if target_h < rh else cv2.INTER_LINEAR)

    hdr_h = 30
    gap_w = 8
    canvas_w = new_lw + gap_w + new_rw
    canvas = np.full((hdr_h + target_h, canvas_w, 3), 245, dtype=np.uint8)
    # Header strips: green for expected original, red for rendered error
    canvas[:hdr_h, :new_lw] = (62, 130, 32)
    canvas[:hdr_h, new_lw : new_lw + gap_w] = (30, 35, 48)
    canvas[:hdr_h, new_lw + gap_w :] = (40, 48, 195)
    cv2.putText(canvas, left_label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, right_label, (new_lw + gap_w + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[hdr_h:, :new_lw] = l_rs
    canvas[hdr_h:, new_lw : new_lw + gap_w] = (30, 35, 48)
    canvas[hdr_h:, new_lw + gap_w :] = r_rs
    return canvas


def _save_bgr_png(path: Path, img) -> None:
    ok, buf = cv2.imencode(".png", img)
    if ok:
        path.write_bytes(buf.tobytes())


def _extract_measure_xml_snippets(mxl_path: Path, measure_nums: list[str], max_chars: int = 8000) -> str:
    import xml.etree.ElementTree as ET

    if not measure_nums or not mxl_path.is_file():
        return ""
    want = {str(m).strip() for m in measure_nums if str(m).strip()}
    if not want:
        return ""
    try:
        raw = mxl_path.read_text(encoding="utf-8", errors="ignore")
        idx = raw.find("<score-partwise")
        if idx < 0:
            return ""
        root = ET.fromstring(raw[idx:])
        blocks: list[str] = []
        for pi, p_el in enumerate(root.findall("part")):
            for m_el in p_el.findall("measure"):
                mn = str(m_el.attrib.get("number", ""))
                if mn in want:
                    s = ET.tostring(m_el, encoding="unicode")
                    blocks.append(f"<!-- P{pi + 1} M{mn} -->\n{s}")
        out = "\n".join(blocks)
        if len(out) > max_chars:
            out = out[:max_chars] + "\n<!-- ... truncated ... -->"
        return out
    except Exception:
        return ""


_FB_ID_RE = re.compile(r"^fb_[A-Za-z0-9_]+$")
_FB_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")


def _norm_box(raw_box) -> list[float]:
    if not raw_box or len(raw_box) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    nx1, ny1, nx2, ny2 = [max(0.0, min(1.0, float(v))) for v in raw_box]
    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1
    return [nx1, ny1, nx2, ny2]


@app.post("/api/feedback")
def api_feedback(payload: dict):
    import numpy as np

    run_id = str(payload.get("run_id", "")).strip()
    items = payload.get("items") or []
    d = _validate_rid(run_id)
    if d is None or not (d / "result.json").is_file():
        return JSONResponse({"error": f"找不到识别记录: {run_id}"}, status_code=404)
    if not isinstance(items, list) or not items:
        return JSONResponse({"error": "没有可导出的框选标注"}, status_code=400)

    res_meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
    fname = str(res_meta.get("filename", run_id))
    fb_id = f"fb_{time.strftime('%Y%m%d_%H%M%S')}_{run_id}"
    fb_dir = FEEDBACK_DIR / fb_id
    suffix_n = 1
    while fb_dir.exists():
        fb_id = f"fb_{time.strftime('%Y%m%d_%H%M%S')}_{run_id}_{suffix_n}"
        fb_dir = FEEDBACK_DIR / fb_id
        suffix_n += 1
    fb_dir.mkdir(parents=True, exist_ok=True)

    mxl_path = d / "recognized.musicxml"
    enriched_items: list[dict] = []
    compare_urls: list[dict] = []
    md_lines = [
        f"# DelightOMR Studio 框选对照反馈 ({fb_id})",
        "",
        f"- **曲目**: `{fname}`",
        f"- **Run ID**: `{run_id}` | **引擎**: `{res_meta.get('engine', '')}` | **小节**: {res_meta.get('measures', 0)} | **音符**: {res_meta.get('notes_count', 0)}",
        f"- **MusicXML**: `{mxl_path.as_posix()}`",
        "",
    ]
    prompt_lines = [f"我在 DelightOMR Studio 框出了 {len(items)} 处对照问题（曲目：{fname}，run：{run_id}）："]

    for idx, it in enumerate(items, start=1):
        category = str(it.get("category", "其他"))
        note = str(it.get("note", "")).strip() or "(未填写备注)"

        # Backwards-compatible parsing: accept paired {orig_box, score_box} OR legacy {pane, page, bbox_norm}
        orig_box = it.get("orig_box")
        score_box = it.get("score_box")
        if orig_box is None and score_box is None:
            legacy_pane = str(it.get("pane", "orig"))
            legacy_obj = {
                "page": max(1, int(it.get("page", 1))),
                "bbox_norm": _norm_box(it.get("bbox_norm")),
                "svg_measures": [str(m) for m in (it.get("svg_measures") or []) if str(m).strip()],
                "svg_ids": [str(s) for s in (it.get("svg_ids") or []) if str(s).strip()][:30],
            }
            if legacy_pane == "orig":
                orig_box = legacy_obj
            else:
                score_box = legacy_obj

        rec: dict = {
            "index": idx,
            "paired": bool(orig_box and score_box),
            "category": category,
            "note": note,
        }
        orig_boxed_bgr = None
        score_boxed_bgr = None
        tags: list[str] = []
        detail_lines: list[str] = []

        if orig_box:
            o_page = max(1, int(orig_box.get("page", 1)))
            nx1, ny1, nx2, ny2 = _norm_box(orig_box.get("bbox_norm"))
            tags.append(f"原谱P{o_page}")
            orig_fp = d / "pages" / f"orig_p{o_page}.png"
            dets_fp = d / "pages" / f"dets_p{o_page}.json"
            o_rec: dict = {"page": o_page, "bbox_norm": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)]}
            if orig_fp.is_file():
                gray = imread_gray(orig_fp)
                if gray is not None:
                    H, W = gray.shape[:2]
                    bx1, by1 = int(round(nx1 * W)), int(round(ny1 * H))
                    bx2, by2 = int(round(nx2 * W)), int(round(ny2 * H))
                    o_rec["bbox_px"] = [bx1, by1, bx2, by2]
                    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    orig_boxed_bgr, raw_crop = _crop_with_red_box(
                        bgr, bx1, by1, bx2, by2, pad_frac=0.20, color_bgr=(90, 190, 40)
                    )
                    cp_boxed = fb_dir / f"crop_{idx}_orig.png"
                    cp_raw = fb_dir / f"crop_{idx}_orig_raw.png"
                    _save_bgr_png(cp_boxed, orig_boxed_bgr)
                    _save_bgr_png(cp_raw, raw_crop)
                    o_rec["crop_path"] = str(cp_boxed)
                    o_rec["crop_raw_path"] = str(cp_raw)
                    detail_lines.append(f"- 原谱样式截图 (绿框): `{cp_boxed.as_posix()}` (净图: `{cp_raw.as_posix()}`)")
                    detail_lines.append(f"- 原谱像素框: `[{bx1}, {by1}, {bx2}, {by2}]` (整页 `{W}x{H}`)")
            if dets_fp.is_file():
                d_json = json.loads(dets_fp.read_text(encoding="utf-8"))
                px1, py1, px2, py2 = o_rec.get("bbox_px", [0, 0, int(d_json.get("width", 0)), int(d_json.get("height", 0))])
                ov_dets = [
                    x for x in (d_json.get("dets") or [])
                    if float(x["x2"]) >= px1 - 15 and float(x["x1"]) <= px2 + 15
                    and float(x["y2"]) >= py1 - 15 and float(x["y1"]) <= py2 + 15
                ]
                ov_dets.sort(key=lambda x: -float(x.get("conf", 0.0)))
                ov_dets = ov_dets[:60]
                ov_beams = [
                    x for x in (d_json.get("beam_polys") or [])
                    if float(x["x2"]) >= px1 - 15 and float(x["x1"]) <= px2 + 15
                    and max(float(x["y1"]), float(x["y2"])) >= py1 - 15
                    and min(float(x["y1"]), float(x["y2"])) <= py2 + 15
                ]
                ov_beams.sort(key=lambda x: -float(x.get("conf", 0.0)))
                ov_beams = ov_beams[:40]
                o_rec["overlapping_dets"] = ov_dets
                o_rec["overlapping_beams"] = ov_beams
                detail_lines.append(f"- 重叠检测框 ({len(ov_dets)} 个):")
                for od in ov_dets[:30]:
                    detail_lines.append(f"  - `{od['cls']}` conf={od.get('conf', 0):.3f} box=({od['x1']},{od['y1']},{od['x2']},{od['y2']})")
                if ov_beams:
                    detail_lines.append(f"- 重叠 Beam-OBB 框 ({len(ov_beams)} 个):")
                    for ob in ov_beams[:20]:
                        detail_lines.append(f"  - `{ob['cls']}` conf={ob.get('conf', 0):.3f} x=({ob['x1']}->{ob['x2']}) y=({ob['y1']}->{ob['y2']}) slope={ob.get('slope', 0):.3f}")
            rec["orig_box"] = o_rec

        if score_box:
            s_page = max(1, int(score_box.get("page", 1)))
            nx1, ny1, nx2, ny2 = _norm_box(score_box.get("bbox_norm"))
            svg_measures = [str(m) for m in (score_box.get("svg_measures") or []) if str(m).strip()]
            svg_ids = [str(s) for s in (score_box.get("svg_ids") or []) if str(s).strip()][:30]
            ms_str = (" M" + ",M".join(svg_measures)) if svg_measures else ""
            tags.append(f"渲染谱P{s_page}{ms_str}")
            svg_fp = d / "svg" / f"score_p{s_page}.svg"
            s_rec: dict = {
                "page": s_page,
                "bbox_norm": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                "svg_measures": svg_measures,
                "svg_ids": svg_ids,
            }
            if svg_fp.is_file():
                try:
                    import resvg_py

                    svg_txt = svg_fp.read_text(encoding="utf-8")
                    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_txt, width=1800)
                    arr = np.frombuffer(png_bytes, np.uint8)
                    rgba = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                    if rgba is not None:
                        if rgba.ndim == 3 and rgba.shape[2] == 4:
                            alpha = rgba[:, :, 3:4] / 255.0
                            bgr = (rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
                        else:
                            bgr = rgba if rgba.ndim == 3 else cv2.cvtColor(rgba, cv2.COLOR_GRAY2BGR)
                        H, W = bgr.shape[:2]
                        bx1, by1 = int(round(nx1 * W)), int(round(ny1 * H))
                        bx2, by2 = int(round(nx2 * W)), int(round(ny2 * H))
                        s_rec["bbox_px"] = [bx1, by1, bx2, by2]
                        score_boxed_bgr, _raw = _crop_with_red_box(
                            bgr, bx1, by1, bx2, by2, pad_frac=0.20, color_bgr=(40, 40, 235)
                        )
                        cp_score = fb_dir / f"crop_{idx}_score.png"
                        _save_bgr_png(cp_score, score_boxed_bgr)
                        s_rec["crop_path"] = str(cp_score)
                        detail_lines.append(f"- 渲染错误截图 (红框): `{cp_score.as_posix()}`")
                except Exception as e:
                    detail_lines.append(f"- 渲染截图失败: `{e}`")
            if svg_measures:
                detail_lines.append(f"- 命中 Verovio 小节: `{', '.join(svg_measures)}`")
                xml_snip = _extract_measure_xml_snippets(mxl_path, svg_measures)
                if xml_snip:
                    s_rec["measure_xml"] = xml_snip
                    detail_lines.append("```xml")
                    detail_lines.append(xml_snip)
                    detail_lines.append("```")
            if svg_ids:
                detail_lines.append(f"- 命中 SVG IDs: `{', '.join(svg_ids[:15])}`")
            rec["score_box"] = s_rec

        m_tag = " <-> ".join(tags) if tags else "未指定"
        md_lines.append(f"## #{idx} [{m_tag} · {category}] {note}")
        if orig_boxed_bgr is not None and score_boxed_bgr is not None:
            comp_bgr = _stitch_side_by_side(orig_boxed_bgr, score_boxed_bgr)
            cp_comp = fb_dir / f"crop_{idx}_compare.png"
            _save_bgr_png(cp_comp, comp_bgr)
            rec["compare_path"] = str(cp_comp)
            md_lines.append(f"- **左右对照图**: `{cp_comp.as_posix()}`")
            compare_urls.append({
                "index": idx,
                "label": f"#{idx} [{m_tag}] {category}",
                "url": f"/api/feedback/file/{fb_id}/{cp_comp.name}",
            })
        elif orig_boxed_bgr is not None:
            compare_urls.append({
                "index": idx,
                "label": f"#{idx} [{m_tag}] {category}",
                "url": f"/api/feedback/file/{fb_id}/crop_{idx}_orig.png",
            })
        elif score_boxed_bgr is not None:
            compare_urls.append({
                "index": idx,
                "label": f"#{idx} [{m_tag}] {category}",
                "url": f"/api/feedback/file/{fb_id}/crop_{idx}_score.png",
            })
        md_lines.extend(detail_lines)
        md_lines.append("")
        prompt_lines.append(f"{idx}. [{m_tag} · {category}] {note}")
        enriched_items.append(rec)

    context_md_path = fb_dir / "context.md"
    context_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    prompt_lines.append(f"反馈包路径：{context_md_path.as_posix()}")
    prompt_lines.append("请读取反馈包与对照截图（原谱绿框 vs 渲染红框），定位系统性根因并修复。")
    copy_prompt = "\n".join(prompt_lines)

    meta = {
        "id": fb_id,
        "run_id": run_id,
        "filename": fname,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "count": len(enriched_items),
        "dir": str(fb_dir),
        "context_md": str(context_md_path),
        "copy_prompt": copy_prompt,
        "compare_urls": compare_urls,
        "items": enriched_items,
    }
    (fb_dir / "feedback.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (FEEDBACK_DIR / "latest.json").write_text(json.dumps({
        "id": fb_id,
        "run_id": run_id,
        "filename": fname,
        "created_at": meta["created_at"],
        "count": meta["count"],
        "dir": meta["dir"],
        "context_md": meta["context_md"],
        "copy_prompt": copy_prompt,
        "compare_urls": compare_urls,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "id": fb_id,
        "dir": str(fb_dir),
        "context_md": str(context_md_path),
        "copy_prompt": copy_prompt,
        "compare_urls": compare_urls,
        "count": len(enriched_items),
    }


@app.get("/api/feedback/file/{fb_id}/{fname}")
def api_feedback_file(fb_id: str, fname: str):
    if not _FB_ID_RE.match(fb_id) or not _FB_FILE_RE.match(fname):
        return JSONResponse({"error": "invalid"}, status_code=400)
    fp = FEEDBACK_DIR / fb_id / fname
    if not fp.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(fp, media_type="image/png")


@app.get("/api/feedback/latest")
def api_feedback_latest():
    fp = FEEDBACK_DIR / "latest.json"
    if not fp.is_file():
        return JSONResponse({"error": "no feedback yet"}, status_code=404)
    return json.loads(fp.read_text(encoding="utf-8"))


@app.get("/api/file/{rid}/orig/{page}")
def api_file_orig(rid: str, page: int):
    d = _validate_rid(rid)
    if d is None or page < 1:
        return JSONResponse({"error": "invalid"}, status_code=404)
    fp = d / "pages" / f"orig_p{page}.png"
    return FileResponse(fp, media_type="image/png") if fp.is_file() else JSONResponse({"error": "not found"}, status_code=404)


@app.get("/api/file/{rid}/dets/{page}")
def api_file_dets(rid: str, page: int):
    d = _validate_rid(rid)
    if d is None or page < 1:
        return JSONResponse({"error": "invalid"}, status_code=404)
    fp = d / "pages" / f"dets_p{page}.json"
    if not fp.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return Response(fp.read_text(encoding="utf-8"), media_type="application/json")


@app.get("/api/file/{rid}/svg/{page}")
def api_file_svg(rid: str, page: int):
    d = _validate_rid(rid)
    if d is None or page < 1:
        return JSONResponse({"error": "invalid"}, status_code=404)
    fp = d / "svg" / f"score_p{page}.svg"
    return Response(fp.read_text(encoding="utf-8"), media_type="image/svg+xml") if fp.is_file() else JSONResponse({"error": "not found"}, status_code=404)


@app.get("/api/file/{rid}/{kind}")
def api_file_kind(rid: str, kind: str):
    d = _validate_rid(rid)
    if d is None:
        return JSONResponse({"error": "invalid"}, status_code=404)
    if kind == "mxl":
        fp = d / "recognized.musicxml"
        return FileResponse(fp, filename="recognized.musicxml", media_type="application/xml") if fp.is_file() else JSONResponse({"error": "not found"}, status_code=404)
    if kind == "midi":
        fp = d / "out.mid"
        return FileResponse(fp, filename="recognized.mid", media_type="audio/midi") if fp.is_file() else JSONResponse({"error": "not found"}, status_code=404)
    if kind == "manifest":
        fp = d / "manifest.json"
        return FileResponse(fp, filename="manifest.json", media_type="application/json") if fp.is_file() else JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse({"error": "unknown kind"}, status_code=404)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)
