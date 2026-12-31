"""bench_smt.py — Fair CPU-only head-to-head benchmark of PRAIG SMT weights vs DelightOMR.

Strictly runs on CPU (CUDA_VISIBLE_DEVICES='') so active GPU training is never disturbed.
Scores Suites A & B with the exact SHA-256 locked omr.evaluate_strict.evaluate_musicxml_strict.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2
import numpy as np
import torch
from music21 import converter, stream as m21stream

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from omr.evaluate import cached_truth
from omr.evaluate_strict import evaluate_musicxml_strict
from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
from omr.reconstruct import _norm_det, detect_staff_lines_subpixel, group_systems_and_parts
from omr.two_stage import detect_two_stage
from scripts.rsi_adversarial_gate import _slice_truth_page

from smt_model.configuration_smt import SMTConfig
from smt_model.modeling_smt import SMTModelForCausalLM
from safetensors.torch import load_file as load_safetensors

SMT_FP_DIR = Path(r"D:\omr_data\smt_weights\PRAIG__smt-fp-grandstaff")
SMT_SYS_DIR = Path(r"D:\omr_data\smt_weights\PRAIG__smt-grandstaff")
OUT_JSON = Path(r"D:\omr_data\smt_weights\smt_benchmark_report.json")


def load_smt_local(model_dir: Path) -> SMTModelForCausalLM:
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict["use_flash_attn"] = False
    cfg_dict["_attn_implementation_internal"] = None
    # Note: SMTConfig expects attn_heads (not num_attn_heads) in __init__
    if "num_attn_heads" in cfg_dict and "attn_heads" not in cfg_dict:
        cfg_dict["attn_heads"] = cfg_dict.pop("num_attn_heads")
    cfg = SMTConfig(**cfg_dict)
    model = SMTModelForCausalLM(cfg)
    sd = load_safetensors(str(model_dir / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded {model_dir.name}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print("  missing sample:", missing[:5], flush=True)
    if unexpected:
        print("  unexpected sample:", unexpected[:5], flush=True)
    model.eval()
    return model


@torch.no_grad()
def smt_predict_timed(
    model: SMTModelForCausalLM,
    img_gray: np.ndarray,
    max_steps: int,
    timeout_s: float = 180.0,
) -> tuple[list[str], float, bool]:
    """Greedy decode with wall-clock safety cap; returns (tokens, elapsed_s, timed_out)."""
    t0 = time.time()
    x = torch.from_numpy(img_gray.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    enc = model.forward_encoder(x)
    bos_id = model.w2i["<bos>"]
    eos_tok = "<eos>"
    seq = torch.tensor([[bos_id]], dtype=torch.long)
    out_toks: list[str] = []
    timed_out = False
    cap = min(max_steps, model.maxlen - 1)
    for step in range(cap):
        if time.time() - t0 > timeout_s:
            timed_out = True
            break
        out = model.forward_decoder(enc, seq, return_weights=False)
        nxt = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        tok = model.i2w.get(str(nxt), model.i2w.get(nxt, ""))
        if tok == eos_tok:
            break
        out_toks.append(tok)
    return out_toks, time.time() - t0, timed_out


def normalize_bekern_to_kern(raw_toks: list[str]) -> str:
    """Convert raw SMT beKern/eKern tokens to clean Humdrum **kern text."""
    text = "".join(raw_toks)
    text = text.replace("<b>", "\n").replace("<s>", " ").replace("<t>", "\t").replace("·", "")
    # Clean stray special tokens and convert **ekern_1.0 / **bekern headers to **kern for music21
    text = text.replace("<bos>", "").replace("<eos>", "").replace("<pad>", "")
    text = re.sub(r"\*\*(?:ekern[\w.\-]*|bekern[\w.\-]*)", "**kern", text)
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Determine max spine count from data lines (first few lines with tabs)
    n_spines = 2
    for ln in lines[:10]:
        cols = ln.split("\t")
        if len(cols) >= 2 and not ln.startswith("!"):
            n_spines = len(cols)
            break
    if not lines[0].startswith("**"):
        lines.insert(0, "\t".join(["**kern"] * n_spines))
    # Fix header spine mismatch if needed
    fixed_lines: list[str] = []
    cur_spines = len(lines[0].split("\t"))
    for ln in lines:
        if ln.startswith("!"):
            continue
        cols = ln.split("\t")
        # Track *^ / *v roughly; skip completely broken lines
        if ln.startswith("=") and len(cols) == 1:
            cols = [cols[0]] * cur_spines
        elif "*^" in cols:
            cur_spines += sum(1 for c in cols if c == "*^")
        elif "*v" in cols:
            # merge adjacent *v
            nv = sum(1 for c in cols if c == "*v")
            if nv >= 2:
                cur_spines = max(1, cur_spines - (nv - 1))
        fixed_lines.append("\t".join(cols))
    # Append closing *- if missing
    last_cols = fixed_lines[-1].split("\t")
    if not all(c == "*-" for c in last_cols):
        fixed_lines.append("\t".join(["*-"] * max(1, cur_spines)))
    return "\n".join(fixed_lines) + "\n"


def _strip_ekern_modifiers(kern_txt: str) -> str:
    """Strip eKern/beKern-only visual modifier markers that can trip music21's Humdrum parser."""
    cleaned_lines: list[str] = []
    for ln in kern_txt.splitlines():
        if ln.startswith("*staff"):
            continue
        ln = re.sub(r"([#n\-])([yXjZi])", r"\1", ln)
        ln = re.sub(r"\[([yXjZi])", "[", ln)
        ln = re.sub(r"([LJKT\[_\]])([<>])", r"\1", ln)
        ln = ln.replace("<>", "")
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines) + "\n"


def kern_to_score(kern_txt: str) -> tuple[m21stream.Score | None, str]:
    """Parse **kern via music21; returns (Score | None, method_tag)."""
    if not kern_txt.strip():
        return None, "empty"
    try:
        sc = converter.parseData(kern_txt, format="humdrum")
        if sc and len(list(sc.flatten().notes)) > 0:
            return sc, "music21_humdrum"
    except Exception as e:
        err = str(e)[:120]
    else:
        err = "zero_notes"
    # Fallback 1: strip eKern visual modifiers and retry
    try:
        sc_m = converter.parseData(_strip_ekern_modifiers(kern_txt), format="humdrum")
        if sc_m and len(list(sc_m.flatten().notes)) > 0:
            return sc_m, "music21_ekern_clean"
    except Exception:
        pass
    # Fallback 2: strip malformed lines/extra spine ops and retry simple 2-spine
    try:
        simple = []
        for ln in _strip_ekern_modifiers(kern_txt).splitlines():
            cols = ln.split("\t")
            if ln.startswith(("**", "*clef", "*k[", "*M", "*-")) or ln.startswith("="):
                simple.append("\t".join(cols[:2] if len(cols) >= 2 else [cols[0], cols[0]]))
            elif ln.startswith("*"):
                continue
            elif len(cols) >= 2:
                simple.append(f"{cols[0]}\t{cols[1]}")
        sc2 = converter.parseData("\n".join(simple) + "\n", format="humdrum")
        if sc2 and len(list(sc2.flatten().notes)) > 0:
            return sc2, "music21_2spine_repair"
    except Exception:
        pass
    return None, f"parse_fail:{err}"


def crop_grand_systems(gray: np.ndarray, full_m, tile_m) -> list[np.ndarray]:
    """Use DelightOMR's detector to crop each grand-staff system at SMT native height=256."""
    dets = detect_two_stage(gray, full_m, tile_m, stage1_imgsz=640, stage2_imgsz=1024, conf=0.25, dyn_conf=0.15)
    norm = [_norm_det(d) for d in dets]
    staff_raw = sorted([d for d in norm if d["cls"] == "staff"], key=lambda s: s["y1"])
    staves = [detect_staff_lines_subpixel(gray, s) for s in staff_raw]
    barlines = [d for d in norm if d["cls"] == "barline"]
    braces = [d for d in norm if d["cls"] == "brace"]
    systems, _ = group_systems_and_parts(staves, braces, barlines)
    H, W = gray.shape[:2]
    crops: list[np.ndarray] = []
    for sys_st in systems:
        d_s = float(np.median([s["d_staff"] for s in sys_st]))
        sy1 = max(0, int(round(min(s["y_top"] for s in sys_st) - 3.5 * d_s)))
        sy2 = min(H, int(round(max(s["y_bottom"] for s in sys_st) + 3.5 * d_s)))
        sx1 = max(0, int(round(min(s["x1"] for s in sys_st) - 2.5 * d_s)))
        sx2 = min(W, int(round(max(s["x2"] for s in sys_st) + 1.0 * d_s)))
        ch, cw = sy2 - sy1, sx2 - sx1
        if ch < 24 or cw < 64:
            continue
        scale = 256.0 / float(ch)
        nw = min(3056, max(64, int(round(cw * scale))))
        crop = cv2.resize(gray[sy1:sy2, sx1:sx2], (nw, 256), interpolation=cv2.INTER_AREA)
        crops.append(crop)
    return crops


def merge_system_scores_to_musicxml(sys_scores: list[m21stream.Score], out_xml: Path) -> tuple[int, int]:
    """Concatenate decoded per-system Scores sequentially into one MusicXML for evaluation."""
    merged_parts: list[m21stream.Part] = []
    beat_off = 0.0
    m_off = 0
    for sc in sys_scores:
        parts = list(sc.parts)
        if not parts:
            continue
        while len(merged_parts) < len(parts):
            merged_parts.append(m21stream.Part(id=f"P{len(merged_parts)+1}"))
        # music21's Humdrum parser already outputs RH=Part 0, LH=Part 1! Keep native order.
        ordered = parts
        max_span = 0.0
        max_ms = 0
        for pi, p in enumerate(ordered):
            ms = list(p.getElementsByClass("Measure"))
            if not ms:
                # wrap loose elements into a single measure
                m_wrap = m21stream.Measure(number=m_off + 1)
                for el in list(p.flatten().notesAndRests):
                    m_wrap.insert(float(el.offset), el)
                ms = [m_wrap]
            max_ms = max(max_ms, len(ms))
            for mi, m in enumerate(ms):
                m.number = m_off + mi + 1
                merged_parts[pi].insert(beat_off + float(m.offset), m)
            max_span = max(max_span, float(p.highestTime))
        beat_off += max_span
        m_off += max_ms
    sc_out = m21stream.Score()
    for p in merged_parts:
        sc_out.insert(0, p)
    sc_out.write("musicxml", out_xml)
    return len(merged_parts), sum(len(list(p.flatten().notes)) for p in merged_parts)


def run_eval_score(sc_truth, hyp_xml: Path, lcfg: dict) -> dict:
    res = evaluate_musicxml_strict(
        sc_truth, hyp_xml,
        onset_tol=float(lcfg["onset_tol"]),
        dur_tol=float(lcfg["dur_tol"]) if float(lcfg["dur_tol"]) < 50 else None,
        voice_exact=bool(lcfg["voice_exact"]),
        allow_shift=bool(lcfg["allow_shift"]),
    )
    return {
        "strict_note_f1": round(float(res["strict_note_f1"]), 4),
        "pitch_only_f1": round(float(res["pitch_only_f1"]), 4),
        "relaxed_note_f1": round(float(res["relaxed_note_f1"]), 4),
        "health_score": round(float(res["health_score"]), 2),
        "cost_per_100_notes": round(float(res["cost_per_100_notes"]), 2),
        "t0_errors": int(res["t0_errors"]),
        "t1_errors": int(res["t1_errors"]),
    }


def main() -> None:
    from ultralytics import YOLO

    t_all = time.time()
    ladder = json.loads((ROOT / "training" / "adversarial_ladder.json").read_text(encoding="utf-8"))
    lcfg = ladder["levels"][0]

    print("=== Loading DelightOMR layout detectors (CPU) & PRAIG SMT weights ===", flush=True)
    full_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_full159_best.pt"))
    tile_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"))
    smt_sys = load_smt_local(SMT_SYS_DIR)
    smt_fp = load_smt_local(SMT_FP_DIR)

    # Prepare Suite A & B sources
    all_srcs = sorted(p for p in (ROOT / "data" / "eval_pool").iterdir() if p.is_file() and p.suffix.lower() in (".krn", ".xml", ".musicxml"))
    src_map = {}
    for p in all_srcs:
        for k in ("mazurka-52", "001-1a-HO", "artfugue-002"):
            if k in p.name:
                src_map[k] = p
    truth_cache = {}
    for k, src in src_map.items():
        mp, _, _, _ = cached_truth(src)
        sc_full = converter.parse(src)
        pms = {m for m, pg in mp.items() if pg == 1}
        truth_cache[k] = _slice_truth_page(sc_full, pms, pno=1)

    report: dict = {"device": "cpu", "suite_a_leipzig": {}, "suite_b_crossfont": {}, "suite_c_unseen_clean120": {}}

    with tempfile.TemporaryDirectory(prefix="smt_bench_") as td:
        tmp = Path(td)

        def eval_smt_sys_page(tag: str, gray: np.ndarray, sc_truth=None) -> dict:
            crops = crop_grand_systems(gray, full_m, tile_m)
            t0 = time.time()
            sys_scores = []
            parse_ok = 0
            parse_msgs = []
            total_toks = 0
            n_to = 0
            raw_samples = []
            for si, cr in enumerate(crops):
                toks, el_s, to = smt_predict_timed(smt_sys, cr, max_steps=600, timeout_s=90.0)
                total_toks += len(toks)
                if to:
                    n_to += 1
                ktxt = normalize_bekern_to_kern(toks)
                if si == 0:
                    raw_samples.append(ktxt[:400])
                sc_s, method = kern_to_score(ktxt)
                parse_msgs.append(method)
                if sc_s is not None:
                    parse_ok += 1
                    sys_scores.append(sc_s)
            elapsed = time.time() - t0
            out = {
                "tag": tag,
                "n_systems": len(crops),
                "parse_ok_systems": parse_ok,
                "parse_rate": round(parse_ok / max(1, len(crops)), 3),
                "parse_methods": parse_msgs,
                "total_tokens": total_toks,
                "timed_out_systems": n_to,
                "elapsed_s": round(elapsed, 1),
                "tok_per_s": round(total_toks / max(0.01, elapsed), 1),
                "kern_preview_sys0": raw_samples[0] if raw_samples else "",
            }
            if sys_scores:
                hyp_xml = tmp / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', tag)}_sys.musicxml"
                try:
                    n_p, n_n = merge_system_scores_to_musicxml(sys_scores, hyp_xml)
                    out["parts"] = n_p
                    out["notes"] = n_n
                    if sc_truth is not None:
                        out["metrics"] = run_eval_score(sc_truth, hyp_xml, lcfg)
                except Exception as e:
                    out["merge_error"] = str(e)[:150]
            return out

        def eval_smt_fp_page(tag: str, gray: np.ndarray, sc_truth=None) -> dict:
            H, W = gray.shape[:2]
            scale = min(2100.0 / float(W), 2970.0 / float(H))
            nw, nh = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
            resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
            toks, el_s, to = smt_predict_timed(smt_fp, resized, max_steps=1800, timeout_s=120.0)
            ktxt = normalize_bekern_to_kern(toks)
            sc_p, method = kern_to_score(ktxt)
            out = {
                "tag": tag,
                "input_wh": [nw, nh],
                "total_tokens": len(toks),
                "timed_out": to,
                "elapsed_s": round(el_s, 1),
                "tok_per_s": round(len(toks) / max(0.01, el_s), 1),
                "parse_method": method,
                "kern_preview": ktxt[:400],
            }
            if sc_p is not None:
                hyp_xml = tmp / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', tag)}_fp.musicxml"
                try:
                    # Flip spine order for 2-spine grandstaff -> RH=P1, LH=P2
                    merge_system_scores_to_musicxml([sc_p], hyp_xml)
                    out["notes"] = len(list(sc_p.flatten().notes))
                    if sc_truth is not None:
                        out["metrics"] = run_eval_score(sc_truth, hyp_xml, lcfg)
                except Exception as e:
                    out["merge_error"] = str(e)[:150]
            return out

        print("\n=== SUITE A: Locked eval_pool (Leipzig) ===", flush=True)
        for k in ("mazurka-52", "001-1a-HO", "artfugue-002"):
            tk = make_toolkit(120, font="Leipzig")
            tk.loadFile(str(ensure_ascii(src_map[k])))
            gray = svg_str_to_gray(tk.renderToSVG(1))
            r_sys = eval_smt_sys_page(f"{k}_Leipzig", gray, truth_cache[k])
            print(f"  [SMT-sys] {k:12s} | parsed={r_sys['parse_ok_systems']}/{r_sys['n_systems']} | {r_sys['elapsed_s']}s ({r_sys['tok_per_s']} tok/s) | metrics={r_sys.get('metrics')}", flush=True)
            report["suite_a_leipzig"][k] = {"smt_grandstaff": r_sys}

        # Run full-page SMT-FP on mazurka-52 (1 honest timing + accuracy probe with 180s cap)
        tk_fp = make_toolkit(120, font="Leipzig")
        tk_fp.loadFile(str(ensure_ascii(src_map["mazurka-52"])))
        gray_fp = svg_str_to_gray(tk_fp.renderToSVG(1))
        r_fp = eval_smt_fp_page("mazurka-52_Leipzig", gray_fp, truth_cache["mazurka-52"])
        print(f"  [SMT-FP ] mazurka-52   | tok={r_fp['total_tokens']} to={r_fp['timed_out']} | {r_fp['elapsed_s']}s ({r_fp['tok_per_s']} tok/s) | parse={r_fp['parse_method']} | metrics={r_fp.get('metrics')}", flush=True)
        report["suite_a_leipzig"]["mazurka-52"]["smt_fp_grandstaff"] = r_fp

        print("\n=== SUITE B: Cross-Font (Leland / Bravura / Petaluma) ===", flush=True)
        for font in ("Leland", "Bravura", "Petaluma"):
            report["suite_b_crossfont"][font] = {}
            for k in ("mazurka-52", "001-1a-HO"):
                tk = make_toolkit(120, font=font)
                tk.loadFile(str(ensure_ascii(src_map[k])))
                gray = svg_str_to_gray(tk.renderToSVG(1))
                r_sys = eval_smt_sys_page(f"{k}_{font}", gray, truth_cache[k])
                print(f"  [SMT-sys] {font:8s} {k:10s} | parsed={r_sys['parse_ok_systems']}/{r_sys['n_systems']} | {r_sys['elapsed_s']}s | metrics={r_sys.get('metrics')}", flush=True)
                report["suite_b_crossfont"][font][k] = r_sys

        print("\n=== SUITE C: Strictly Unseen Non-Verovio Real Scores (clean120) ===", flush=True)
        c120 = ROOT / "data" / "eval_set" / "clean120"
        unseen_list = []
        for fn in sorted(c120.iterdir()):
            if "Goldberg Variation 16" in fn.name and "-p1.png" in fn.name:
                unseen_list.append(("Goldberg16-p1", fn))
            elif "Mikrokosmos 144" in fn.name and "-p1.png" in fn.name:
                unseen_list.append(("Mikrokosmos144-p1", fn))
        for tag, fp in unseen_list:
            data = np.fromfile(str(fp), dtype=np.uint8)
            gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            r_sys = eval_smt_sys_page(tag, gray, None)
            print(f"  [SMT-sys] {tag:18s} | parsed={r_sys['parse_ok_systems']}/{r_sys['n_systems']} | notes={r_sys.get('notes')} | {r_sys['elapsed_s']}s | methods={r_sys['parse_methods']}", flush=True)
            report["suite_c_unseen_clean120"][tag] = r_sys

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED: {OUT_JSON} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
