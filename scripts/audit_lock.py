"""audit_lock.py — VisualListen SHA-256 锁定裁判、数据防泄漏与配置硬约束护栏。

借鉴自实战 Auto-Research/RSI reflex: 单靠自然语言 prompt 约束不住多轮迭代漂移，
用 SHA-256 白名单 + 断言门控在代码层锁死评测裁判、Lockbox 盲测集与单分辨率章程。

用法:
    python scripts/audit_lock.py --init
    python scripts/audit_lock.py --verify
    python scripts/audit_lock.py --check-dataset D:/omr_data/domain_tiles_159_v2
    python scripts/audit_lock.py --check-config training/configs/visuallisten_tiles159_v2_large.yaml
    python scripts/audit_lock.py --gate <prev_e2e.json> <new_e2e.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = ROOT / "training" / "evaluator_lock.json"

LOCKED_CODE = [
    "omr/evaluate.py",
    "omr/cost_model.py",
    "scripts/eval_full159.py",
    "scripts/eval_two_stage_e2e.py",
]

LOCKED_GT = [
    "data/glyph_testset/boxes_exact.json",
    "data/glyph_testset/full159_index.json",
]

CHARTER = {
    "locked_stage2_imgsz": 1024,
    "locked_rect": True,
    "locked_workers": 0,
    "locked_fliplr": 0.0,
    "locked_flipud": 0.0,
    "locked_mosaic": 0.0,
    "min_clean_exact_pos_f1": 0.96,
    "require_zero_leakage": True,
}

HARD_EXCLUDED_SUBSTRINGS = (
    "mazurka50", "mazurka51", "mazurka52",
    "prelude2802", "artfugue", "bwv1080",
    "goldberg", "bwv988", "bartok", "mikrokosmos",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_manifest(rel_dir: str) -> dict[str, str]:
    d = ROOT / rel_dir
    out = {}
    if d.is_dir():
        for p in sorted(d.rglob("*")):
            if p.is_file():
                out[p.relative_to(ROOT).as_posix()] = _sha256(p)
    return out


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _piece_group(stem: str) -> str:
    s = re.sub(r"_scan$", "", stem)
    s = re.sub(r"_s\d+_t\d+$", "", s)
    s = re.sub(r"_p\d+$", "", s)
    return s.replace("_szr", "")


def init_lock() -> dict:
    pool_dir = ROOT / "data" / "eval_pool"
    pool_files = sorted(p for p in pool_dir.iterdir() if p.is_file() and p.suffix.lower() in (".krn", ".xml", ".musicxml"))
    dev10 = [p.name for p in pool_files[:10]]
    lockbox14 = [p.name for p in pool_files[10:]]

    manifest = {
        "charter": CHARTER,
        "code": {rel: _sha256(ROOT / rel) for rel in LOCKED_CODE},
        "ground_truth": {rel: _sha256(ROOT / rel) for rel in LOCKED_GT},
        "eval_sources": _dir_manifest("data/eval_sources"),
        "eval_pool": _dir_manifest("data/eval_pool"),
        "eval_pool_split": {"dev10": dev10, "lockbox14": lockbox14},
    }
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify_lock() -> tuple[bool, list[str]]:
    if not LOCK_PATH.is_file():
        return False, [f"MISSING lock file: {LOCK_PATH}"]
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    errors = []
    for section in ("code", "ground_truth", "eval_sources", "eval_pool"):
        for rel, expected in lock.get(section, {}).items():
            fp = ROOT / rel
            if not fp.is_file():
                errors.append(f"MISSING [{section}] {rel}")
                continue
            actual = _sha256(fp)
            if actual != expected:
                errors.append(f"TAMPERED [{section}] {rel}: {actual[:12]} != {expected[:12]}")
    return len(errors) == 0, errors


def check_dataset(ds_dir: Path) -> tuple[bool, dict]:
    errors = []
    train_p = ds_dir / "train.txt"
    val_p = ds_dir / "val.txt"
    if not train_p.is_file() or not val_p.is_file():
        return False, {"ok": False, "errors": [f"Missing train.txt/val.txt in {ds_dir}"]}

    train_lines = [l.strip() for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_lines = [l.strip() for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_groups = {_piece_group(Path(l).stem) for l in train_lines}
    val_groups = {_piece_group(Path(l).stem) for l in val_lines}
    overlap = sorted(train_groups & val_groups)
    if overlap:
        errors.append(f"TRAIN/VAL piece overlap: {len(overlap)} groups (e.g. {overlap[:5]})")

    val_scans = [Path(l).name for l in val_lines if Path(l).stem.endswith("_scan")]
    if val_scans:
        errors.append(f"Augmented _scan tiles leaked into val.txt: {len(val_scans)}")

    # Check source filenames against locked eval_sources & eval_pool
    locked_keys = set(HARD_EXCLUDED_SUBSTRINGS)
    if LOCK_PATH.is_file():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        for rel in list(lock.get("eval_sources", {})) + list(lock.get("eval_pool", {})):
            k = _norm_key(Path(rel).stem)
            if len(k) >= 6:
                locked_keys.add(k)

    leaks = []
    for l in train_lines + val_lines:
        nk = _norm_key(Path(l).stem)
        for lk in locked_keys:
            if lk in nk:
                leaks.append((Path(l).name, lk))
                break
        if len(leaks) >= 10:
            break
    if leaks:
        errors.append(f"Potential eval leakage detected: {leaks[:10]}")

    report = {
        "ok": len(errors) == 0,
        "dataset": str(ds_dir),
        "train_tiles": len(train_lines),
        "val_tiles": len(val_lines),
        "train_pieces": len(train_groups),
        "val_pieces": len(val_groups),
        "overlap": len(overlap),
        "val_scan_count": len(val_scans),
        "eval_leaks": len(leaks),
        "errors": errors,
    }
    return report["ok"], report


def check_config(cfg_path: Path) -> tuple[bool, dict]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    errors = []
    checks = {
        "imgsz": (cfg.get("imgsz"), CHARTER["locked_stage2_imgsz"]),
        "rect": (cfg.get("rect"), CHARTER["locked_rect"]),
        "fliplr": (float(cfg.get("fliplr", 0.0)), CHARTER["locked_fliplr"]),
        "flipud": (float(cfg.get("flipud", 0.0)), CHARTER["locked_flipud"]),
        "mosaic": (float(cfg.get("mosaic", 0.0)), CHARTER["locked_mosaic"]),
    }
    for k, (actual, expected) in checks.items():
        if actual != expected:
            errors.append(f"{k}={actual!r} != locked {expected!r}")
    wk = cfg.get("workers", 0)
    if not (isinstance(wk, int) and 0 <= wk <= 4):
        errors.append(f"workers={wk!r} not in allowed [0, 4]")
    return len(errors) == 0, {"ok": len(errors) == 0, "config": str(cfg_path), "errors": errors}


def _composite(rep: dict) -> float:
    m = rep["musicxml_e2e"]
    d = rep["detection"]
    return round(
        0.45 * float(m["note_f1_mean"])
        + 0.25 * float(m["dyn_f1_mean"])
        + 0.20 * float(d["exact_30"]["val"]["F1"])
        + 0.10 * float(d["exact_iou50"]["pos"]["F1"]),
        4,
    )


def _page_score(rep: dict, page_name: str) -> float | None:
    for r in rep.get("musicxml_e2e", {}).get("per_page", []):
        if r.get("page") == page_name:
            return float(r["note_f1"])
    return None


def gate_compare(prev_path: Path, new_path: Path) -> tuple[bool, dict]:
    lock_ok, lock_errs = verify_lock()
    if not lock_ok:
        return False, {"ok": False, "reason": "EVALUATOR_LOCK_FAILED", "errors": lock_errs}

    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))
    p_comp = _composite(prev)
    n_comp = _composite(new)
    p_epos = float(prev["detection"]["exact_30"]["pos"]["F1"])
    n_epos = float(new["detection"]["exact_30"]["pos"]["F1"])
    p_m52 = _page_score(prev, "mazurka-52-p1")
    n_m52 = _page_score(new, "mazurka-52-p1")

    errors = []
    if not (n_comp > p_comp):
        errors.append(f"composite {n_comp:.4f} <= prev {p_comp:.4f}")
    if n_epos < p_epos - 0.005:
        errors.append(f"exact_pos {n_epos:.4f} regressed >0.005 vs {p_epos:.4f}")
    if p_m52 is not None and n_m52 is not None and n_m52 < p_m52 - 0.015:
        errors.append(f"mazurka-52-p1 {n_m52:.4f} regressed >0.015 vs {p_m52:.4f}")

    res = {
        "ok": len(errors) == 0,
        "prev_composite": p_comp,
        "new_composite": n_comp,
        "delta_composite": round(n_comp - p_comp, 4),
        "prev_exact_pos": p_epos,
        "new_exact_pos": n_epos,
        "prev_mazurka52_p1": p_m52,
        "new_mazurka52_p1": n_m52,
        "errors": errors,
    }
    return res["ok"], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--check-dataset", default="")
    ap.add_argument("--check-config", default="")
    ap.add_argument("--gate", nargs=2, metavar=("PREV_JSON", "NEW_JSON"))
    args = ap.parse_args()

    if args.init:
        m = init_lock()
        print(f"LOCK INITIALIZED -> {LOCK_PATH}")
        print(f"  code={len(m['code'])}, gt={len(m['ground_truth'])}, eval_sources={len(m['eval_sources'])}, "
              f"eval_pool={len(m['eval_pool'])} (dev10={len(m['eval_pool_split']['dev10'])}, lockbox14={len(m['eval_pool_split']['lockbox14'])})")
        return

    if args.verify:
        ok, errs = verify_lock()
        if ok:
            print("AUDIT LOCK OK")
            return
        print("AUDIT LOCK FAILED:\n  " + "\n  ".join(errs), file=sys.stderr)
        sys.exit(1)

    if args.check_dataset:
        ok, rep = check_dataset(Path(args.check_dataset))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        sys.exit(0 if ok else 1)

    if args.check_config:
        ok, rep = check_config(Path(args.check_config))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        sys.exit(0 if ok else 1)

    if args.gate:
        ok, rep = gate_compare(Path(args.gate[0]), Path(args.gate[1]))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        sys.exit(0 if ok else 1)

    ap.print_help()


if __name__ == "__main__":
    main()
