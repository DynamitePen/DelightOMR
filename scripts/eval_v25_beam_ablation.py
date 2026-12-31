"""eval_v25_beam_ablation.py — SHA-256 锁定 19 页 eval_pool Strict v2 全量消融实验脚本。

对比维度:
- v1 (硬/软节拍) vs v1 + Beam-OBB (硬/软节拍)
- Hybrid(v2, beam=3) vs Hybrid(v2.5, beam=1) vs Hybrid(v2.5, beam=3 mild)
- Hybrid(v2.5 + Beam-OBB): strict / soft / nogate 三种节拍门控模式
- 自动输出三向误差归因 (dur_gap / onset_gap / pitch_miss_extra_gap) 与最佳模式最差 5 页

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

ALL_MODES = [
    "v1_hard",
    "v1_soft",
    "v1_beam_hard",
    "v1_beam_soft",
    "hyb_v2_b3",
    "hyb_v25_b1_strict",
    "hyb_v25_b3_mild",
    "hyb_v25_beam_b1_strict",
    "hyb_v25_beam_b1_soft",
    "hyb_v25_beam_b1_nogate",
]
BEAM_MODES = {
    "v1_beam_hard",
    "v1_beam_soft",
    "hyb_v25_beam_b1_strict",
    "hyb_v25_beam_b1_soft",
    "hyb_v25_beam_b1_nogate",
}
V2_MODES = {"hyb_v2_b3"}
V25_MODES = {
    "hyb_v25_b1_strict",
    "hyb_v25_b3_mild",
    "hyb_v25_beam_b1_strict",
    "hyb_v25_beam_b1_soft",
    "hyb_v25_beam_b1_nogate",
}


def _summarize(rows: list[dict], mode: str) -> dict:
    if not rows:
        return {"mode": mode, "n_pages": 0}
    mean_sf = float(np.mean([r["strict_note_f1"] for r in rows]))
    mean_pf = float(np.mean([r["pitch_only_f1"] for r in rows]))
    mean_rf = float(np.mean([r["relaxed_note_f1"] for r in rows]))
    summary = {
        "mode": mode,
        "n_pages": len(rows),
        "mean_strict_note_f1": round(mean_sf, 4),
        "mean_pitch_only_f1": round(mean_pf, 4),
        "mean_relaxed_note_f1": round(mean_rf, 4),
        "mean_dur_exact_rate": round(float(np.mean([r["dur_exact_rate"] for r in rows])), 4),
        "mean_skeleton_score": round(float(np.mean([r["skeleton_score"] for r in rows])), 4),
        "mean_beat_conservation_rate": round(float(np.mean([r["beat_conservation_rate"] for r in rows])), 4),
        "mean_expression_score": round(float(np.mean([r["expression_score"] for r in rows])), 4),
        "mean_health_score": round(float(np.mean([r["health_score"] for r in rows])), 3),
        "mean_cost_per_100_notes": round(float(np.mean([r["cost_per_100_notes"] for r in rows])), 2),
        "total_t0_errors": int(sum(r["t0_errors"] for r in rows)),
        "total_t1_errors": int(sum(r["t1_errors"] for r in rows)),
        "mean_strict_composite": round(float(np.mean([r["strict_composite"] for r in rows])), 4),
        "error_attribution": {
            "dur_gap": round(mean_pf - mean_sf, 4),
            "onset_gap": round(mean_rf - mean_pf, 4),
            "pitch_miss_extra_gap": round(1.0 - mean_rf, 4),
        },
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="19-page locked Strict v2 ablation for v2.5 + Beam-OBB + soft-beat modes.")
    ap.add_argument("--v2-ckpt", type=str, default=str(ROOT / "data" / "runs" / "delightomr_v2_pro_robust_best.pt"))
    ap.add_argument("--v2-vocab", type=str, default=rstr(DATA_ROOT / r"delightomr_v2\vocab.json"))
    ap.add_argument("--v25-ckpt", type=str, default=str(ROOT / "data" / "runs" / "delightomr_v25_grand_best.pt"))
    ap.add_argument("--v25-vocab", type=str, default=rstr(DATA_ROOT / r"delightomr_v25_grand\vocab.json"))
    ap.add_argument("--beam-obb-ckpt", type=str, default=str(ROOT / "data" / "runs" / "delightomr_beam_obb_best.pt"))
    ap.add_argument("--skip-beam-obb", action="store_true")
    ap.add_argument("--beam-obb-imgsz", type=int, default=1024)
    ap.add_argument("--beam-obb-conf", type=float, default=0.30)
    ap.add_argument("--n-pieces", type=int, default=10)
    ap.add_argument("--max-pages", type=int, default=2)
    ap.add_argument("--modes", type=str, default="", help="Comma-separated subset of modes; empty runs all available.")
    ap.add_argument("--out", type=str, default=rstr(DATA_ROOT / r"delightomr_v25_grand\ablation_19p_strict_v2.json"))
    args = ap.parse_args()

    from music21 import converter
    from ultralytics import YOLO
    from omr.beam_obb import detect_beams_obb
    from omr.evaluate import cached_truth
    from omr.evaluate_strict import evaluate_musicxml_strict
    from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
    from omr.reconstruct import reconstruct_score, write_musicxml_safe
    from omr.two_stage import detect_two_stage
    from omr.v2_infer import load_v2_bundle, reconstruct_score_hybrid
    from omr.v25_infer import load_v25_bundle, reconstruct_score_v25_hybrid
    from scripts.rsi_adversarial_gate import _slice_truth_page

    has_beam = (not args.skip_beam_obb) and Path(args.beam_obb_ckpt).is_file()
    if args.modes.strip():
        requested = [m.strip() for m in args.modes.split(",") if m.strip()]
        invalid = [m for m in requested if m not in ALL_MODES]
        if invalid:
            raise ValueError(f"Unknown mode(s): {invalid}. Valid: {ALL_MODES}")
    else:
        requested = list(ALL_MODES)

    active_modes: list[str] = []
    for m in requested:
        if m in BEAM_MODES and not has_beam:
            print(f"[SKIP] {m} (Beam-OBB ckpt unavailable: {args.beam_obb_ckpt})", flush=True)
            continue
        active_modes.append(m)
    if not active_modes:
        raise RuntimeError("No active modes to evaluate.")

    ladder = json.loads((ROOT / "training" / "adversarial_ladder.json").read_text(encoding="utf-8"))
    lcfg = ladder["levels"][0]  # L1_bronze (locked Strict v2 baseline)

    t0 = time.time()
    print(f"Active modes ({len(active_modes)}): {active_modes}", flush=True)
    full_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_full159_best.pt"))
    tile_m = YOLO(str(ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"))
    obb_m = YOLO(args.beam_obb_ckpt) if (has_beam and any(m in BEAM_MODES for m in active_modes)) else None

    need_v2 = any((m in V2_MODES or m in V25_MODES) for m in active_modes) and Path(args.v2_ckpt).is_file()
    need_v25 = any(m in V25_MODES for m in active_modes)
    v2_model = v2_vocab = v25_model = v25_vocab = device = None
    if need_v2:
        v2_model, v2_vocab, device = load_v2_bundle(args.v2_ckpt, args.v2_vocab)
        print(f"Loaded v2: {args.v2_ckpt}", flush=True)
    if need_v25:
        v25_model, v25_vocab, device = load_v25_bundle(args.v25_ckpt, args.v25_vocab, device=device)
        print(f"Loaded v2.5: {args.v25_ckpt}", flush=True)
    if obb_m is not None:
        print(f"Loaded Beam-OBB: {args.beam_obb_ckpt}", flush=True)

    srcs = sorted(
        p for p in (ROOT / "data" / "eval_pool").iterdir()
        if p.is_file() and p.suffix.lower() in (".krn", ".xml", ".musicxml")
    )[: args.n_pieces]

    # Cache detection + Beam-OBB ONCE per page so all modes run strictly apples-to-apples and fast
    page_cache: list[dict] = []
    for src in srcs:
        tk = make_toolkit(120)
        if not tk.loadFile(str(ensure_ascii(src))):
            continue
        mp, _, _, _ = cached_truth(src)
        sc_full = converter.parse(src)
        n_pg = min(tk.getPageCount(), args.max_pages)
        for pno in range(1, n_pg + 1):
            svg = tk.renderToSVG(pno)
            if not svg:
                continue
            gray = svg_str_to_gray(svg)
            dets = detect_two_stage(
                gray, full_m, tile_m, stage1_imgsz=640, stage2_imgsz=1024, conf=0.25, dyn_conf=0.15,
            )
            beam_polys = None
            if obb_m is not None:
                staff_boxes = [d for d in dets if d.get("cls") == "staff"]
                beam_polys = detect_beams_obb(
                    gray, staff_boxes, obb_m, imgsz=args.beam_obb_imgsz, conf=args.beam_obb_conf,
                )
            pms = {m for m, pg in mp.items() if pg == pno}
            sc_truth_pg = _slice_truth_page(sc_full, pms, pno=pno)
            page_cache.append({
                "src_stem": src.stem,
                "pno": pno,
                "tag": f"{src.stem}-p{pno}",
                "gray": gray,
                "dets": dets,
                "beam_polys": beam_polys,
                "truth": sc_truth_pg,
            })
    print(f"Cached {len(page_cache)} pages in {time.time() - t0:.1f}s.", flush=True)

    def _run_mode(mode: str, pc: dict, st_prev: dict | None):
        gray = pc["gray"]
        dets = pc["dets"]
        bpolys = pc["beam_polys"]
        if mode == "v1_hard":
            return reconstruct_score(gray, dets, initial_state=st_prev, soft_beat_mode=False)
        if mode == "v1_soft":
            return reconstruct_score(gray, dets, initial_state=st_prev, soft_beat_mode=True)
        if mode == "v1_beam_hard":
            return reconstruct_score(gray, dets, initial_state=st_prev, beam_polys=bpolys, soft_beat_mode=False)
        if mode == "v1_beam_soft":
            return reconstruct_score(gray, dets, initial_state=st_prev, beam_polys=bpolys, soft_beat_mode=True)
        if mode == "hyb_v2_b3":
            return reconstruct_score_hybrid(
                gray, dets, v2_model, v2_vocab, device, initial_state=st_prev, beam_size=3,
            )
        if mode == "hyb_v25_b1_strict":
            return reconstruct_score_v25_hybrid(
                gray, dets, v25_model, v25_vocab, device, initial_state=st_prev,
                beam_size=1, v2_model=v2_model, v2_vocab=v2_vocab,
                soft_beat_mode=False, beat_gate="strict",
            )
        if mode == "hyb_v25_b3_mild":
            return reconstruct_score_v25_hybrid(
                gray, dets, v25_model, v25_vocab, device, initial_state=st_prev,
                beam_size=3, beat_bonus=(0.3, 0.3, 0.15), v2_model=v2_model, v2_vocab=v2_vocab,
                soft_beat_mode=False, beat_gate="strict",
            )
        if mode == "hyb_v25_beam_b1_strict":
            return reconstruct_score_v25_hybrid(
                gray, dets, v25_model, v25_vocab, device, initial_state=st_prev,
                beam_size=1, beam_polys=bpolys, v2_model=v2_model, v2_vocab=v2_vocab,
                soft_beat_mode=False, beat_gate="strict",
            )
        if mode == "hyb_v25_beam_b1_soft":
            return reconstruct_score_v25_hybrid(
                gray, dets, v25_model, v25_vocab, device, initial_state=st_prev,
                beam_size=1, beam_polys=bpolys, v2_model=v2_model, v2_vocab=v2_vocab,
                soft_beat_mode=True, beat_gate="soft",
            )
        if mode == "hyb_v25_beam_b1_nogate":
            return reconstruct_score_v25_hybrid(
                gray, dets, v25_model, v25_vocab, device, initial_state=st_prev,
                beam_size=1, beam_polys=bpolys, v2_model=v2_model, v2_vocab=v2_vocab,
                soft_beat_mode=True, beat_gate="none",
            )
        raise ValueError(f"Unhandled mode: {mode}")

    per_page: dict[str, list[dict]] = {}
    summary_all: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="eval_v25_ablation_") as td:
        tmp = Path(td)
        for mode in active_modes:
            tm = time.time()
            rows: list[dict] = []
            prev_stem = None
            st_prev = None
            for pc in page_cache:
                if pc["src_stem"] != prev_stem:
                    st_prev = None
                    prev_stem = pc["src_stem"]
                sc_h, diag = _run_mode(mode, pc, st_prev)
                st_prev = diag.get("final_state")
                hp = tmp / f"{pc['tag']}_{mode}.musicxml"
                write_musicxml_safe(sc_h, hp)
                res = evaluate_musicxml_strict(
                    pc["truth"], hp,
                    onset_tol=float(lcfg["onset_tol"]),
                    dur_tol=float(lcfg["dur_tol"]) if float(lcfg["dur_tol"]) < 50 else None,
                    voice_exact=bool(lcfg["voice_exact"]),
                    allow_shift=bool(lcfg["allow_shift"]),
                )
                res["page"] = pc["tag"]
                for k_extra in ("hybrid_v2_used", "hybrid_v25_used", "hybrid_v2_fallback_used", "hybrid_v1_kept"):
                    if k_extra in diag:
                        res[k_extra] = diag[k_extra]
                rows.append(res)
            per_page[mode] = rows
            sm = _summarize(rows, mode)
            sm["elapsed_sec"] = round(time.time() - tm, 1)
            summary_all[mode] = sm
            ea = sm["error_attribution"]
            print(
                f"[{mode:22s}] sF1={sm['mean_strict_note_f1']:.4f} | pF1={sm['mean_pitch_only_f1']:.4f} "
                f"| rF1={sm['mean_relaxed_note_f1']:.4f} | durEx={sm['mean_dur_exact_rate']:.4f} "
                f"| skel={sm['mean_skeleton_score']:.4f} | beatC={sm['mean_beat_conservation_rate']:.4f} "
                f"| expr={sm['mean_expression_score']:.4f} | health={sm['mean_health_score']:.2f}% "
                f"| cost={sm['mean_cost_per_100_notes']:.2f} | T0/T1={sm['total_t0_errors']}/{sm['total_t1_errors']} "
                f"| comp={sm['mean_strict_composite']:.4f} | gap(dur/ons/pit)="
                f"{ea['dur_gap']:.4f}/{ea['onset_gap']:.4f}/{ea['pitch_miss_extra_gap']:.4f} "
                f"({sm['elapsed_sec']:.1f}s)",
                flush=True,
            )

    best_mode = max(
        active_modes,
        key=lambda m: (summary_all[m]["mean_strict_note_f1"], summary_all[m]["mean_health_score"]),
    )
    worst_5 = sorted(per_page[best_mode], key=lambda r: (r["strict_note_f1"], r["health_score"]))[:5]
    worst_5_brief = [
        {
            "page": r["page"],
            "strict_note_f1": r["strict_note_f1"],
            "pitch_only_f1": r["pitch_only_f1"],
            "relaxed_note_f1": r["relaxed_note_f1"],
            "dur_exact_rate": r["dur_exact_rate"],
            "health_score": r["health_score"],
            "cost_per_100_notes": r["cost_per_100_notes"],
            "t0_errors": r["t0_errors"],
            "t1_errors": r["t1_errors"],
        }
        for r in worst_5
    ]

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_pages": len(page_cache),
        "level": lcfg["name"],
        "v2_ckpt": args.v2_ckpt,
        "v25_ckpt": args.v25_ckpt,
        "beam_obb_ckpt": args.beam_obb_ckpt if has_beam else None,
        "elapsed_sec": round(time.time() - t0, 1),
        "best_mode": best_mode,
        "worst_5_pages_best_mode": worst_5_brief,
        "summary": summary_all,
        "per_page": per_page,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== BEST MODE: {best_mode} ===", flush=True)
    print(json.dumps(summary_all[best_mode], ensure_ascii=False, indent=2), flush=True)
    print("=== WORST 5 PAGES (BEST MODE) ===", flush=True)
    for w in worst_5_brief:
        print(" ", json.dumps(w, ensure_ascii=False), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
