"""rsi_adversarial_gate.py — 单调 5 级对抗 RSI 裁判（最高 L5_diamond 99.5% 严格标准）。

原则:
- 棘轮只能升级 L -> L+1，永不降级放水;
- 裁判脚本 (`cost_model_v2.py`, `evaluate_strict.py`, `adversarial_ladder.json`) 由 SHA-256 锁定，防作弊篡改;
- 每次评测自动输出按 T0–T6 代价排序的失败归因简报 (`adversarial_brief.json`)。

用法:
    python scripts/rsi_adversarial_gate.py --init-lock
    python scripts/rsi_adversarial_gate.py --verify-lock
    python scripts/rsi_adversarial_gate.py --verify-lock --eval-pool-strict --n-pieces 10
    python scripts/rsi_adversarial_gate.py --verify-lock --forever-test-sample 15
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import hashlib
import json
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.evaluate_strict import evaluate_musicxml_strict  # noqa: E402

LADDER_PATH = ROOT / "training" / "adversarial_ladder.json"
LOCK_PATH = ROOT / "training" / "strict_referee_lock.json"
STATE_PATH = ROOT / "training" / "adversarial_state.json"
LOCKED_FILES = [
    "omr/cost_model_v2.py",
    "omr/evaluate_strict.py",
    "training/adversarial_ladder.json",
]

DEFAULT_STAGE1_PT = ROOT / "data" / "runs" / "visuallisten_full159_best.pt"
DEFAULT_STAGE2_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"
MANIFEST_V3 = Path(rstr(DATA_ROOT / r"dataset_v3\manifest_master.jsonl"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def init_lock() -> dict:
    hashes = {rel: _sha256(ROOT / rel) for rel in LOCKED_FILES}
    lock = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": hashes}
    LOCK_PATH.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    if not STATE_PATH.is_file():
        STATE_PATH.write_text(
            json.dumps({"current_level": 1, "history": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"Strict referee lock initialized: {LOCK_PATH}")
    return lock


def verify_lock() -> tuple[bool, list[str]]:
    if not LOCK_PATH.is_file():
        return False, [f"Missing {LOCK_PATH}"]
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    errs = []
    for rel, expected in lock.get("files", {}).items():
        fp = ROOT / rel
        if not fp.is_file():
            errs.append(f"MISSING {rel}")
        elif _sha256(fp) != expected:
            errs.append(f"TAMPERED {rel}")
    return len(errs) == 0, errs


def _load_level(level_num: int) -> dict:
    ladder = json.loads(LADDER_PATH.read_text(encoding="utf-8"))
    for lv in ladder["levels"]:
        if int(lv["level"]) == int(level_num):
            return lv
    return ladder["levels"][-1]


def _slice_truth_page(sc_full, pms: set[int], pno: int = 1):
    """从整首 music21 Score 中按小节号集合切出单页子 Score。

    - pno == 1 且存在弱起小节 0 时，保留第 0 小节避免假 -3.0 偏移与 T1 误报;
    - pno > 1 时若页首小节缺显式谱号/调号/拍号，继承 `min(pms)` 之前**最后一个**生效状态。
    """
    import copy
    from music21 import stream as m21stream, clef as m21clef, key as m21key, meter as m21meter
    if not pms:
        return sc_full
    lo, hi = min(pms), max(pms)
    sub = m21stream.Score()
    for p in sc_full.parts:
        all_ms = list(p.getElementsByClass(m21stream.Measure))
        inc_lo = 0 if (pno == 1 and any(m.number == 0 for m in all_ms)) else lo
        ms = [m for m in all_ms if m.number in pms or (m.number is not None and inc_lo <= m.number <= hi)]
        if not ms:
            continue
        prior_ms = [m for m in all_ms if m.number is not None and m.number < inc_lo]
        np_part = m21stream.Part(id=p.id)
        first_m = copy.deepcopy(ms[0])
        if not next(iter(first_m.getElementsByClass(m21clef.Clef)), None):
            cl = None
            for pm in prior_ms:
                found = list(pm.getElementsByClass(m21clef.Clef))
                if found:
                    cl = found[-1]
            if cl is None:
                cl = next(iter(p.recurse().getElementsByClass(m21clef.Clef)), None)
            if cl is not None:
                first_m.insert(0.0, copy.deepcopy(cl))
        if not next(iter(first_m.getElementsByClass(m21key.KeySignature)), None):
            ks = None
            for pm in prior_ms:
                found = list(pm.getElementsByClass(m21key.KeySignature))
                if found:
                    ks = found[-1]
            if ks is None:
                ks = next(iter(p.recurse().getElementsByClass(m21key.KeySignature)), None)
            if ks is not None:
                first_m.insert(0.0, copy.deepcopy(ks))
        if not next(iter(first_m.getElementsByClass(m21meter.TimeSignature)), None):
            ts = None
            for pm in prior_ms:
                found = list(pm.getElementsByClass(m21meter.TimeSignature))
                if found:
                    ts = found[-1]
            if ts is None:
                ts = next(iter(p.recurse().getElementsByClass(m21meter.TimeSignature)), None)
            if ts is not None:
                first_m.insert(0.0, copy.deepcopy(ts))
        np_part.append(first_m)
        for m in ms[1:]:
            np_part.append(m)
        sub.insert(0, np_part)
    return sub if len(sub.parts) > 0 else sc_full


def _eval_eval_pool(level_cfg: dict, full_pt: Path, tile_pt: Path, n_pieces: int, max_pages: int = 2) -> list[dict]:
    from music21 import converter
    from ultralytics import YOLO
    from omr.evaluate import cached_truth
    from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
    from omr.reconstruct import reconstruct_score
    from omr.two_stage import detect_two_stage

    full_m = YOLO(str(full_pt))
    tile_m = YOLO(str(tile_pt))
    srcs = sorted(
        p for p in (ROOT / "data" / "eval_pool").iterdir()
        if p.is_file() and p.suffix.lower() in (".krn", ".xml", ".musicxml")
    )[:n_pieces]

    rows = []
    with tempfile.TemporaryDirectory(prefix="strict_adv_") as td:
        tmp = Path(td)
        for src in srcs:
            tk = make_toolkit(120)
            src_a = ensure_ascii(src)
            if not tk.loadFile(str(src_a)):
                try:
                    sc_norm = converter.parse(src)
                    p_norm = tmp / f"{src.stem}_norm.xml"
                    sc_norm.write("musicxml", p_norm)
                    if not tk.loadFile(str(p_norm)):
                        continue
                except Exception:
                    continue
            mp, _tn_all, _td_all, _tw_all = cached_truth(src)
            sc_full = converter.parse(src)
            n_pg = min(tk.getPageCount(), max_pages)
            prev_state = None
            for pno in range(1, n_pg + 1):
                svg = tk.renderToSVG(pno)
                if not svg:
                    continue
                gray = svg_str_to_gray(svg)
                dets = detect_two_stage(gray, full_m, tile_m, stage1_imgsz=640, stage2_imgsz=1024, conf=0.25, dyn_conf=0.15)
                sc_hyp, diag = reconstruct_score(gray, dets, initial_state=prev_state)
                prev_state = diag.get("final_state")
                hyp_xml = tmp / f"{src.stem}_p{pno}.musicxml"
                try:
                    sc_hyp.write("musicxml", hyp_xml)
                except Exception:
                    sc_hyp.write("musicxml", hyp_xml, makeNotation=False)
                pms = {m for m, pg in mp.items() if pg == pno}
                sc_truth_pg = _slice_truth_page(sc_full, pms, pno=pno)
                res = evaluate_musicxml_strict(
                    sc_truth_pg,
                    hyp_xml,
                    onset_tol=float(level_cfg["onset_tol"]),
                    dur_tol=float(level_cfg["dur_tol"]) if float(level_cfg["dur_tol"]) < 50 else None,
                    voice_exact=bool(level_cfg["voice_exact"]),
                    allow_shift=bool(level_cfg["allow_shift"]),
                )
                res["page"] = f"{src.stem}-p{pno}"
                rows.append(res)
                print(
                    f"  [STRICT {level_cfg['name']}] {res['page']:22s} | "
                    f"sF1={res['strict_note_f1']:.3f} rF1={res['relaxed_note_f1']:.3f} "
                    f"dur={res['dur_exact_rate']:.3f} beatCons={res['beat_conservation_rate']:.2f} "
                    f"dynF1={res['dyn_f1']:.2f}(t={res['dyn_truth']}) "
                    f"health={res['health_score']:.1f}% T0={res['t0_errors']} T1={res['t1_errors']}",
                    flush=True,
                )
    return rows


def _eval_forever_sample(level_cfg: dict, full_pt: Path, tile_pt: Path, n_samples: int, seed: int = 2026) -> list[dict]:
    from ultralytics import YOLO
    from omr.io import imread_gray
    from omr.reconstruct import reconstruct_score
    from omr.two_stage import detect_two_stage

    metas = [
        json.loads(ln)
        for ln in MANIFEST_V3.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cands = [m for m in metas if m["split"] == "forever_test" and int(m.get("n_pages_total", 99)) == 1 and m.get("pages")]
    rng = random.Random(seed)
    rng.shuffle(cands)
    chosen = cands[:n_samples]

    full_m = YOLO(str(full_pt))
    tile_m = YOLO(str(tile_pt))
    rows = []
    with tempfile.TemporaryDirectory(prefix="strict_ft_") as td:
        tmp = Path(td)
        for m in chosen:
            gray = imread_gray(m["pages"][0])
            if gray is None:
                continue
            dets = detect_two_stage(gray, full_m, tile_m, stage1_imgsz=640, stage2_imgsz=1024, conf=0.25, dyn_conf=0.15)
            sc_hyp, _diag = reconstruct_score(gray, dets)
            hyp_xml = tmp / f"{m['piece_id']}.musicxml"
            try:
                sc_hyp.write("musicxml", hyp_xml)
            except Exception:
                sc_hyp.write("musicxml", hyp_xml, makeNotation=False)
            res = evaluate_musicxml_strict(
                m["musicxml"],
                hyp_xml,
                onset_tol=float(level_cfg["onset_tol"]),
                dur_tol=float(level_cfg["dur_tol"]) if float(level_cfg["dur_tol"]) < 50 else None,
                voice_exact=bool(level_cfg["voice_exact"]),
                allow_shift=bool(level_cfg["allow_shift"]),
            )
            res["page"] = m["piece_id"]
            res["stratum"] = m["stratum"]
            rows.append(res)
            print(
                f"  [FT {level_cfg['name']}] {m['piece_id']:12s} ({m['stratum'][:18]:18s}) | "
                f"sF1={res['strict_note_f1']:.3f} rF1={res['relaxed_note_f1']:.3f} "
                f"health={res['health_score']:.1f}% T0={res['t0_errors']} T1={res['t1_errors']}",
                flush=True,
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-lock", action="store_true")
    ap.add_argument("--verify-lock", action="store_true")
    ap.add_argument("--eval-pool-strict", action="store_true")
    ap.add_argument("--forever-test-sample", type=int, default=0)
    ap.add_argument("--n-pieces", type=int, default=10)
    ap.add_argument("--full-weights", default=str(DEFAULT_STAGE1_PT))
    ap.add_argument("--tile-weights", default=str(DEFAULT_STAGE2_PT))
    args = ap.parse_args()

    if args.init_lock:
        init_lock()
    if args.verify_lock:
        ok, errs = verify_lock()
        if not ok:
            print("STRICT REFEREE LOCK FAILED:", errs)
            sys.exit(1)
        print("STRICT REFEREE LOCK OK")

    if not args.eval_pool_strict and args.forever_test_sample <= 0:
        return

    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.is_file() else {"current_level": 1, "history": []}
    cur_lv = int(state.get("current_level", 1))
    lv_cfg = _load_level(cur_lv)
    print(f"\n=== Adversarial RSI Gate | Level {cur_lv}: {lv_cfg['name']} ===", flush=True)

    rows = []
    mode = "eval_pool"
    if args.eval_pool_strict:
        rows = _eval_eval_pool(lv_cfg, Path(args.full_weights), Path(args.tile_weights), n_pieces=args.n_pieces)
    elif args.forever_test_sample > 0:
        mode = f"forever_test_1p_{args.forever_test_sample}"
        rows = _eval_forever_sample(lv_cfg, Path(args.full_weights), Path(args.tile_weights), n_samples=args.forever_test_sample)

    if not rows:
        print("[ERROR] No pages evaluated")
        sys.exit(1)

    n = len(rows)
    mean_sf1 = round(sum(r["strict_note_f1"] for r in rows) / n, 4)
    mean_rf1 = round(sum(r["relaxed_note_f1"] for r in rows) / n, 4)
    mean_dur = round(sum(r["dur_exact_rate"] for r in rows) / n, 4)
    mean_cons = round(sum(r["beat_conservation_rate"] for r in rows) / n, 4)
    mean_skel = round(sum(r["skeleton_score"] for r in rows) / n, 4)
    mean_health = round(sum(r["health_score"] for r in rows) / n, 3)
    mean_c100 = round(sum(r["cost_per_100_notes"] for r in rows) / n, 2)
    dyn_rows = [r for r in rows if r["dyn_truth"] > 0]
    mean_dyn = round(sum(r["dyn_f1"] for r in dyn_rows) / len(dyn_rows), 4) if dyn_rows else 1.0
    tot_t0 = sum(r["t0_errors"] for r in rows)
    tot_t1 = sum(r["t1_errors"] for r in rows)

    checks = {
        "strict_note_f1": mean_sf1 >= lv_cfg["min_strict_note_f1"],
        "health_score": mean_health >= lv_cfg["min_health"],
        "dyn_f1": mean_dyn >= lv_cfg.get("min_dyn_f1", 0.0),
        "beat_cons": mean_cons >= lv_cfg.get("min_beat_cons", 0.0),
        "t0_errors": tot_t0 <= lv_cfg["max_t0"],
        "t1_errors": tot_t1 <= lv_cfg["max_t1"],
    }
    passed = all(checks.values())

    # 单调棘轮: 仅全项通过时才升级 L -> L+1
    next_lv = min(5, cur_lv + 1) if passed else cur_lv
    ratcheted = (next_lv > cur_lv)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": mode,
        "level": cur_lv,
        "level_name": lv_cfg["name"],
        "n_pages": n,
        "mean_strict_note_f1": mean_sf1,
        "mean_relaxed_note_f1": mean_rf1,
        "mean_dur_exact_rate": mean_dur,
        "mean_beat_conservation": mean_cons,
        "mean_skeleton_score": mean_skel,
        "mean_dyn_f1": mean_dyn,
        "mean_health_score": mean_health,
        "mean_cost_per_100_notes": mean_c100,
        "total_t0_errors": tot_t0,
        "total_t1_errors": tot_t1,
        "checks": checks,
        "passed": passed,
        "ratcheted_to": next_lv,
    }

    # 按 T0–T6 代价排序最差页面归因简报
    worst = sorted(rows, key=lambda r: -r["total_cost"])[:8]
    brief = {
        "summary": summary,
        "top_cost_pages": [
            {
                "page": r["page"],
                "strict_note_f1": r["strict_note_f1"],
                "relaxed_note_f1": r["relaxed_note_f1"],
                "health_score": r["health_score"],
                "total_cost": r["total_cost"],
                "t0": r["t0_errors"],
                "t1": r["t1_errors"],
                "dur_mismatch": r["dur_mismatch_count"],
                "beat_cons": r["beat_conservation_rate"],
                "dyn_f1": r["dyn_f1"],
            }
            for r in worst
        ],
    }

    rep_out = ROOT / "data" / "glyph_testset" / "strict_adversarial_report.json"
    brief_out = ROOT / "data" / "glyph_testset" / "adversarial_brief.json"
    rep_out.write_text(json.dumps({"summary": summary, "per_page": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    brief_out.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")

    state["current_level"] = next_lv
    state.setdefault("history", []).append(summary)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== STRICT ADVERSARIAL SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if ratcheted:
        print(f"🚀 RATCHET ESCALATED: L{cur_lv} -> L{next_lv}!")
    print(f"Saved: {rep_out} | {brief_out}")


if __name__ == "__main__":
    main()
