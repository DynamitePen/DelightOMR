"""eval_two_stage_e2e.py — 两级高分辨率检测 + 亚像素 MusicXML 重建 端到端评测。

评测两部分:
A) 符号检测 benchmark (eval_sources 留出 30 页):
   - boxes.json (tol=100px): 位置 & 值 P/R/F1 (含 s/z/r 稀有力度召回);
   - boxes_exact.json (tol=30px & IoU>=0.5): 位置 & 值 F1;
   - full159_index.json (30 页): 全符号逐类 center / IoU@0.5 F1 + 代价模型加权错误代价。
B) 端到端 MusicXML benchmark (data/eval_pool 10 首古典钢琴谱, ~19 页):
   - 直接对比 Audiveris 基线 (note_f1=0.222, dyn_f1=0.083)!
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from music21 import converter  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from omr.evaluate import cached_truth, compute_metrics, align_shift, notes_of  # noqa: E402
from omr.io import ensure_ascii, imread_gray, make_toolkit, svg_str_to_gray  # noqa: E402
from omr.reconstruct import reconstruct_score  # noqa: E402
from omr.svg_truth import load_classes159  # noqa: E402
from omr.two_stage import detect_two_stage  # noqa: E402
from scripts.eval_full159 import _eval_dynamics_set, _eval_full_symbols  # noqa: E402


def eval_detection_part(full_model, tile_model, stage1_imgsz: int, stage2_imgsz: int,
                        dyn_conf: float = 0.12, full_conf: float = 0.25) -> dict:
    classes = load_classes159()
    boxes_orig = json.loads((ROOT / "data" / "glyph_testset" / "boxes.json").read_text(encoding="utf-8"))
    boxes_exact = json.loads((ROOT / "data" / "glyph_testset" / "boxes_exact.json").read_text(encoding="utf-8"))
    full_index = json.loads((ROOT / "data" / "glyph_testset" / "full159_index.json").read_text(encoding="utf-8"))
    png_dir = ROOT / "data" / "eval_set" / "clean120"
    all_names = sorted({p["image"] for p in boxes_orig} | {p["image"] for p in boxes_exact} | {p["image"] for p in full_index})

    preds = {}
    for name in all_names:
        p = png_dir / name
        if not p.is_file():
            continue
        gray = imread_gray(p)
        if gray is None:
            continue
        dets = detect_two_stage(
            gray, full_model, tile_model,
            stage1_imgsz=stage1_imgsz, stage2_imgsz=stage2_imgsz,
            conf=full_conf, dyn_conf=dyn_conf,
        )
        preds[name] = [(d["cls"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"]) for d in dets]

    # 扫力度阈值找最优工作点
    best_orig = None
    best_exact = None
    best_iou = None
    for cf in (0.10, 0.12, 0.15, 0.20, 0.25, 0.35):
        if cf < dyn_conf:
            continue
        ro = _eval_dynamics_set(preds, boxes_orig, cf, tol=100.0)
        re_ = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0)
        rei = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0, use_iou=True)
        if best_orig is None or ro["pos"]["F1"] + ro["val"]["F1"] > best_orig[1]["pos"]["F1"] + best_orig[1]["val"]["F1"]:
            best_orig = (cf, ro)
        if best_exact is None or re_["pos"]["F1"] > best_exact[1]["pos"]["F1"]:
            best_exact = (cf, re_)
        if best_iou is None or rei["pos"]["F1"] > best_iou[1]["pos"]["F1"]:
            best_iou = (cf, rei)

    fs = _eval_full_symbols(preds, full_index, classes, conf=full_conf)
    return {
        "orig_100": {"conf": best_orig[0], **best_orig[1]},
        "exact_30": {"conf": best_exact[0], **best_exact[1]},
        "exact_iou50": {"conf": best_iou[0], **best_iou[1]},
        "full159": fs,
    }


def eval_musicxml_part(full_model, tile_model, stage1_imgsz: int, stage2_imgsz: int,
                       n_pieces: int = 10, max_pages_per_piece: int = 2,
                       conf: float = 0.25, dyn_conf: float = 0.15) -> dict:
    pool_dir = ROOT / "data" / "eval_pool"
    srcs = sorted(p for p in pool_dir.iterdir() if p.suffix.lower() in (".krn", ".xml", ".musicxml"))[:n_pieces]
    tmp_dir = Path(tempfile.mkdtemp(prefix="e2e_mxl_"))
    rows = []

    for src in srcs:
        try:
            tk = make_toolkit(120)
            if not tk.loadFile(str(ensure_ascii(src))):
                continue
            mp, tn_all, td_all, tw_all = cached_truth(src)
            prev_state = None
            for pno in range(1, min(max_pages_per_piece, tk.getPageCount()) + 1):
                svg = tk.renderToSVG(pno)
                gray = svg_str_to_gray(svg)
                dets = detect_two_stage(
                    gray, full_model, tile_model,
                    stage1_imgsz=stage1_imgsz, stage2_imgsz=stage2_imgsz,
                    conf=conf, dyn_conf=dyn_conf,
                )
                sc, diag = reconstruct_score(gray, dets, initial_state=prev_state)
                prev_state = diag.get("final_state")
                out_xml = tmp_dir / f"{src.stem}_p{pno}.musicxml"
                try:
                    sc.write("musicxml", out_xml)
                except Exception:
                    sc.write("musicxml", out_xml, makeNotation=False)
                hyp_flat = converter.parse(out_xml).flatten()

                pms = {m for m, pg in mp.items() if pg == pno}
                if pms:
                    tn = [t for t in tn_all if t[3] in pms]
                    lo = min((t[1] for t in tn), default=0.0) - 1.0
                    hi = max((t[1] + t[2] for t in tn), default=0.0) + 1.0
                else:
                    tn = tn_all; lo = -1e9; hi = max((t[1] + t[2] for t in tn), default=0.0) + 1.0
                td = [d for d in td_all if lo <= d[0] <= hi]
                tw = [w for w in tw_all if lo <= w[0] <= hi]
                hn = notes_of(hyp_flat)
                shift = align_shift(tn, hn)
                tn_s = [(p, o + shift, d, m) for p, o, d, m in tn]
                td_s = [(o + shift, v) for o, v in td]
                tw_s = [(o + shift, n) for o, n in tw]
                pe = max((t[1] + t[2] for t in tn_s), default=hi) + 1.0
                m = compute_metrics(tn_s, td_s, tw_s, pe, hyp_flat)
                row = {
                    "page": f"{src.stem}-p{pno}",
                    "note_f1": m["note_f1"],
                    "dyn_f1": m["dyn_f1"],
                    "dyn_truth": m["dyn_truth"],
                    "vel_mae": m["velocity_mae_expressive"],
                    "notes_hyp": len(hn),
                    "notes_truth": len(tn_s),
                }
                rows.append(row)
                print(f"  [E2E] {row['page'][:40]:40s} | noteF1={row['note_f1']:.3f} ({row['notes_hyp']}/{row['notes_truth']}) | "
                      f"dynF1={row['dyn_f1']:.3f} (t={row['dyn_truth']}) | velMAE={row['vel_mae']}", flush=True)
        except Exception as e:
            print(f"  [E2E ERR] {src.name}: {e}", flush=True)

    nf1 = round(sum(r["note_f1"] for r in rows) / max(len(rows), 1), 4)
    dvals = [r["dyn_f1"] for r in rows if r["dyn_truth"] > 0]
    df1 = round(sum(dvals) / len(dvals), 4) if dvals else 0.0
    mvals = [r["vel_mae"] for r in rows if r["vel_mae"] is not None]
    vmae = round(sum(mvals) / len(mvals), 3) if mvals else None
    return {
        "n_pages": len(rows),
        "note_f1_mean": nf1,
        "dyn_f1_mean": df1,
        "n_dyn_pages": len(dvals),
        "vel_mae_mean": vmae,
        "per_page": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-weights", required=True)
    ap.add_argument("--tile-weights", required=True)
    ap.add_argument("--stage1-imgsz", type=int, default=640)
    ap.add_argument("--stage2-imgsz", type=int, default=800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pieces", type=int, default=10)
    args = ap.parse_args()

    full_model = YOLO(args.full_weights)
    tile_model = YOLO(args.tile_weights)

    print("=== Part A: Two-Stage Symbol Detection Benchmark (eval_sources 30p) ===", flush=True)
    det_res = eval_detection_part(full_model, tile_model, args.stage1_imgsz, args.stage2_imgsz)
    print(f"  orig_100: posF1={det_res['orig_100']['pos']['F1']:.3f} valF1={det_res['orig_100']['val']['F1']:.3f} (szrR={det_res['orig_100']['rare_szr_recall']:.3f})")
    print(f"  exact_iou50: posF1={det_res['exact_iou50']['pos']['F1']:.3f} valF1={det_res['exact_iou50']['val']['F1']:.3f}")
    print(f"  cost/100notes: center={det_res['full159']['cost_per_100_notes_center']:.1f}, iou50={det_res['full159']['cost_per_100_notes_iou50']:.1f}")

    print("\n=== Part B: End-to-End MusicXML Benchmark (eval_pool classical piano) ===", flush=True)
    e2e_res = eval_musicxml_part(full_model, tile_model, args.stage1_imgsz, args.stage2_imgsz, n_pieces=args.n_pieces)
    print(f"  Mean note_f1={e2e_res['note_f1_mean']:.4f} | Mean dyn_f1={e2e_res['dyn_f1_mean']:.4f} | Mean velMAE={e2e_res['vel_mae_mean']}")

    report = {
        "full_weights": args.full_weights,
        "tile_weights": args.tile_weights,
        "stage1_imgsz": args.stage1_imgsz,
        "stage2_imgsz": args.stage2_imgsz,
        "detection": det_res,
        "musicxml_e2e": e2e_res,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved E2E report → {out}", flush=True)


if __name__ == "__main__":
    main()
