"""eval_v2_strict.py — 在 SHA-256 锁定的 19 页 eval_pool Strict v2 裁判上正面对比 v1 vs v2 vs v1+v2 Hybrid。

绝不修改任何锁定裁判文件; 仅只读调用 omr.evaluate_strict.evaluate_musicxml_strict。
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _summarize(rows: list[dict], label: str) -> dict:
    return {
        "mode": label,
        "n_pages": len(rows),
        "mean_strict_note_f1": round(float(np.mean([r["strict_note_f1"] for r in rows])), 4),
        "mean_relaxed_note_f1": round(float(np.mean([r["relaxed_note_f1"] for r in rows])), 4),
        "mean_health_score": round(float(np.mean([r["health_score"] for r in rows])), 3),
        "mean_cost_per_100_notes": round(float(np.mean([r["cost_per_100_notes"] for r in rows])), 2),
        "total_t0_errors": int(sum(r["t0_errors"] for r in rows)),
        "total_t1_errors": int(sum(r["t1_errors"] for r in rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "data" / "runs" / "delightomr_v2_pro_best.pt"))
    ap.add_argument("--vocab", type=str, default=rstr(DATA_ROOT / r"delightomr_v2\vocab.json"))
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--n-pieces", type=int, default=10)
    ap.add_argument("--max-pages", type=int, default=2)
    ap.add_argument("--out", type=str, default=rstr(DATA_ROOT / r"delightomr_v2\eval_pool_v2_comparison.json"))
    args = ap.parse_args()

    from music21 import converter
    from ultralytics import YOLO
    from omr.evaluate import cached_truth
    from omr.evaluate_strict import evaluate_musicxml_strict
    from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
    from omr.reconstruct import reconstruct_score, write_musicxml_safe
    from omr.two_stage import detect_two_stage
    from omr.v2_infer import load_v2_bundle, reconstruct_score_hybrid, reconstruct_score_v2
    from scripts.rsi_adversarial_gate import _slice_truth_page

    ladder = json.loads((ROOT / "training" / "adversarial_ladder.json").read_text(encoding="utf-8"))
    lcfg = ladder["levels"][0]  # L1_bronze (exact same level as locked Strict v2 baseline!)

    full_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_full159_best.pt"))
    tile_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"))
    v2_model, v2_vocab, device = load_v2_bundle(args.ckpt, args.vocab)
    print(f"Loaded v2 checkpoint: {args.ckpt} (horiz_stride={v2_model.horiz_stride}, beam={args.beam})", flush=True)

    srcs = sorted(
        p for p in (ROOT / "data" / "eval_pool").iterdir()
        if p.is_file() and p.suffix.lower() in (".krn", ".xml", ".musicxml")
    )[: args.n_pieces]

    rows_v1, rows_v2, rows_hyb = [], [], []
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="eval_v2_") as td:
        tmp = Path(td)
        for src in srcs:
            tk = make_toolkit(120)
            if not tk.loadFile(str(ensure_ascii(src))):
                continue
            mp, _, _, _ = cached_truth(src)
            sc_full = converter.parse(src)
            n_pg = min(tk.getPageCount(), args.max_pages)
            st_v1 = st_v2 = st_h = None
            for pno in range(1, n_pg + 1):
                svg = tk.renderToSVG(pno)
                if not svg:
                    continue
                gray = svg_str_to_gray(svg)
                dets = detect_two_stage(gray, full_m, tile_m, stage1_imgsz=640, stage2_imgsz=1024, conf=0.25, dyn_conf=0.15)
                pms = {m for m, pg in mp.items() if pg == pno}
                sc_truth_pg = _slice_truth_page(sc_full, pms, pno=pno)
                tag = f"{src.stem}-p{pno}"

                for name, fn, st_prev, rows_acc in (
                    ("v1", lambda: reconstruct_score(gray, dets, initial_state=st_v1), st_v1, rows_v1),
                    ("v2", lambda: reconstruct_score_v2(gray, dets, v2_model, v2_vocab, device, initial_state=st_v2, beam_size=args.beam), st_v2, rows_v2),
                    ("hyb", lambda: reconstruct_score_hybrid(gray, dets, v2_model, v2_vocab, device, initial_state=st_h, beam_size=args.beam), st_h, rows_hyb),
                ):
                    sc_h, diag = fn()
                    if name == "v1":
                        st_v1 = diag.get("final_state")
                    elif name == "v2":
                        st_v2 = diag.get("final_state")
                    else:
                        st_h = diag.get("final_state")
                    hp = tmp / f"{tag}_{name}.musicxml"
                    write_musicxml_safe(sc_h, hp)
                    res = evaluate_musicxml_strict(
                        sc_truth_pg, hp,
                        onset_tol=float(lcfg["onset_tol"]),
                        dur_tol=float(lcfg["dur_tol"]) if float(lcfg["dur_tol"]) < 50 else None,
                        voice_exact=bool(lcfg["voice_exact"]),
                        allow_shift=bool(lcfg["allow_shift"]),
                    )
                    res["page"] = tag
                    if name == "hyb":
                        res["hybrid_v2_used"] = diag.get("hybrid_v2_used", 0)
                        res["hybrid_v1_kept"] = diag.get("hybrid_v1_kept", 0)
                    rows_acc.append(res)
                print(
                    f"  {tag:18s} | v1={rows_v1[-1]['strict_note_f1']:.3f}({rows_v1[-1]['health_score']:.1f}%) "
                    f"| v2={rows_v2[-1]['strict_note_f1']:.3f}({rows_v2[-1]['health_score']:.1f}%) "
                    f"| hyb={rows_hyb[-1]['strict_note_f1']:.3f}({rows_hyb[-1]['health_score']:.1f}%) "
                    f"[v2_used={rows_hyb[-1].get('hybrid_v2_used',0)}/{rows_hyb[-1].get('hybrid_v2_used',0)+rows_hyb[-1].get('hybrid_v1_kept',0)}]",
                    flush=True,
                )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ckpt": args.ckpt,
        "beam": args.beam,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": {
            "v1": _summarize(rows_v1, "v1_det_geom"),
            "v2": _summarize(rows_v2, "v2_seq_only"),
            "hybrid": _summarize(rows_hyb, "v1_plus_v2_hybrid"),
        },
        "per_page": {
            "v1": rows_v1,
            "v2": rows_v2,
            "hybrid": rows_hyb,
        },
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== HEAD-TO-HEAD STRICT v2 COMPARISON ===", flush=True)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
