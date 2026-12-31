"""train_clean_full.py — 在清洗后的全部 active train (2,077 首) 上做干净全量联合微调并严格 FP32 晋级评测。

特性:
- 显式传入 optimizer='AdamW'，杜绝 Ultralytics 'auto' 静默覆盖 lr0!
- 合并当前 train_cycle 的全部 shard_*.txt 为 train_clean_all.txt;
- 训练前校验 audit_lock 与 twin/cycle isolation;
- 训练后释放显存，使用 FP32 + val_batch=4 在完整 forever_test_all.txt (4,197 tiles) 上评测;
- 严格非回退门禁晋级 (mAP50-95 >= baseline 且 mAP50 >= baseline)，保留备份并清理临时权重。
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.cycle_manager import (  # noqa: E402
    CYCLES_DIR,
    DS_ROOT,
    _load_state as load_state,
    verify_isolation,
)

PROMOTED_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"
BACKUP_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_prev_backup.pt"
BASELINE_JSON = CYCLES_DIR / "clean_baseline_fp32.json"
REPORT_JSON = CYCLES_DIR / "clean_full_run_report.json"


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _build_train_all(cycle_idx: int) -> tuple[Path, int]:
    cdir = CYCLES_DIR / f"train_cycle_{cycle_idx:02d}"
    shards = sorted(cdir.glob("shard_*.txt"))
    if not shards:
        raise FileNotFoundError(f"No shards found in {cdir}")
    seen: set[str] = set()
    lines: list[str] = []
    for sp in shards:
        for raw in sp.read_text(encoding="utf-8").splitlines():
            p = raw.strip()
            if p and p not in seen:
                seen.add(p)
                lines.append(p)
    out_txt = CYCLES_DIR / "train_clean_all.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_txt, len(lines)


def _write_yaml(train_txt: Path, val_txt: Path) -> Path:
    classes = (DS_ROOT / "classes.txt").read_text(encoding="utf-8").strip().splitlines()
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    yp = CYCLES_DIR / "dataset_clean_full.yaml"
    yp.write_text(
        f"path: {DS_ROOT.resolve()}\ntrain: {train_txt.resolve()}\nval: {val_txt.resolve()}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return yp


def _eval_fp32(model_pt: Path, yaml_path: Path, imgsz: int = 1024, batch: int = 4, workers: int = 4) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(model_pt))
    res = m.val(
        data=str(yaml_path),
        imgsz=imgsz,
        rect=True,
        batch=batch,
        workers=workers,
        half=False,
        verbose=False,
        plots=False,
    )
    out = {
        "map50": round(float(res.box.map50), 5),
        "map50_95": round(float(res.box.map), 5),
        "precision": round(float(res.box.mp), 5),
        "recall": round(float(res.box.mr), 5),
    }
    del m
    _clear_cuda()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr0", type=float, default=8e-6)
    ap.add_argument("--optimizer", type=str, default="AdamW")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--val-batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--fraction", type=float, default=1.0, help="Fraction of training data to use (e.g. 0.25 for fast probe)")
    ap.add_argument("--fast-val", action="store_true", help="Gate on 842-tile fold_00 (~49s) before full 4197-tile eval")
    ap.add_argument("--reeval-baseline", action="store_true", help="Re-evaluate current promoted weights in FP32 before training")
    ap.add_argument("--skip-strict-v2", action="store_true", help="Skip 19-page Strict v2 referee at end")
    ap.add_argument("--keep-temp-weights", action="store_true")
    args = ap.parse_args()

    # 1. Hard locks
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_lock.py"), "--verify"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"AUDIT LOCK FAILED:\n{r.stdout}\n{r.stderr}", flush=True)
        sys.exit(1)
    ok_iso, errs_iso = verify_isolation()
    if not ok_iso:
        print("ISOLATION FAILED:", errs_iso, flush=True)
        sys.exit(1)
    assert PROMOTED_PT.is_file(), f"Missing promoted weights: {PROMOTED_PT}"

    st = load_state()
    train_all_txt, n_train_tiles = _build_train_all(st["train_cycle_idx"])
    val_all_txt = CYCLES_DIR / "forever_test_all.txt"
    n_val_tiles = sum(1 for l in val_all_txt.read_text(encoding="utf-8").splitlines() if l.strip())
    yaml_path = _write_yaml(train_all_txt, val_all_txt)

    print(
        f"=== Clean Full-Pool Fine-Tune | train_pieces={st['active_train_pieces']} ({n_train_tiles} tiles) | "
        f"val_pieces={st['active_test_pieces']} ({n_val_tiles} tiles) ===",
        flush=True,
    )

    # 2. Baseline FP32 metrics
    if args.reeval_baseline or not BASELINE_JSON.is_file():
        print(f"[1/4] Re-evaluating current {PROMOTED_PT.name} baseline in FP32 (val_batch={args.val_batch})...", flush=True)
        base = _eval_fp32(PROMOTED_PT, yaml_path, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers)
    else:
        bdata = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        base = bdata["metrics"]
        print(f"[1/4] Loaded clean FP32 baseline from {BASELINE_JSON.name}", flush=True)
    print(f"  BASELINE (FP32): mAP50={base['map50']:.5f}, mAP50-95={base['map50_95']:.5f}, P={base['precision']:.5f}, R={base['recall']:.5f}", flush=True)

    fast_val_txt = CYCLES_DIR / "test_cycle_04" / "fold_00.txt"
    fast_base = None
    fast_yaml = None
    if args.fast_val and fast_val_txt.is_file():
        classes = (DS_ROOT / "classes.txt").read_text(encoding="utf-8").strip().splitlines()
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
        fast_yaml = CYCLES_DIR / "dataset_fast_val.yaml"
        fast_yaml.write_text(
            f"path: {DS_ROOT.resolve()}\ntrain: {train_all_txt.resolve()}\nval: {fast_val_txt.resolve()}\nnames:\n{names}\n",
            encoding="utf-8",
        )
        fv_cache = CYCLES_DIR / "fast_val_baseline_fp32.json"
        pt_stat = PROMOTED_PT.stat()
        pt_sig = {"size": pt_stat.st_size, "mtime": round(pt_stat.st_mtime, 2), "val_file": str(fast_val_txt)}
        if fv_cache.is_file() and not args.reeval_baseline:
            fvd = json.loads(fv_cache.read_text(encoding="utf-8"))
            if fvd.get("pt_sig") == pt_sig:
                fast_base = fvd["metrics"]
                print(f"  Loaded cached FAST-VAL baseline ({fast_val_txt.name}): mAP50={fast_base['map50']:.5f}, mAP50-95={fast_base['map50_95']:.5f}", flush=True)
        if fast_base is None:
            print(f"  Computing FAST-VAL FP32 baseline on {fast_val_txt.name} (~49s)...", flush=True)
            fast_base = _eval_fp32(PROMOTED_PT, fast_yaml, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers)
            fv_cache.write_text(json.dumps({"pt_sig": pt_sig, "metrics": fast_base}, indent=2), encoding="utf-8")
            print(f"  FAST-VAL BASELINE (FP32): mAP50={fast_base['map50']:.5f}, mAP50-95={fast_base['map50_95']:.5f}", flush=True)

    # 3. Full-pool fine-tune with explicit optimizer & clean sheet-music hyperparams (no hidden bombs!)
    run_name = f"v3_clean_full_{time.strftime('%Y%m%d_%H%M%S')}"
    t0 = time.time()
    print(
        f"[2/4] Training {run_name} (epochs={args.epochs}, fraction={args.fraction}, optimizer={args.optimizer}, "
        f"lr0={args.lr0}, batch={args.batch}, nbs=16, imgsz={args.imgsz} rect=True, clean_aug=True)...",
        flush=True,
    )
    from ultralytics import YOLO
    model = YOLO(str(PROMOTED_PT))
    model.train(
        data=str(yaml_path),
        name=run_name,
        project=str(ROOT / "data" / "runs"),
        exist_ok=True,
        pretrained=True,
        epochs=args.epochs,
        fraction=args.fraction,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.2,
        cos_lr=True,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0,
        imgsz=args.imgsz,
        rect=True,
        batch=args.batch,
        nbs=16,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        scale=0.0,
        translate=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        erasing=0.0,
        auto_augment=None,
        workers=args.workers,
        amp=True,
        val=False,
        cache=False,
        verbose=True,
        plots=False,
    )
    last_pt = ROOT / "data" / "runs" / run_name / "weights" / "last.pt"
    best_pt = ROOT / "data" / "runs" / run_name / "weights" / "best.pt"
    cand_pt = last_pt if last_pt.is_file() else best_pt
    if not cand_pt.is_file():
        print(f"[ERROR] Missing trained weights: {last_pt}", flush=True)
        sys.exit(1)
    del model
    _clear_cuda()
    train_min = round((time.time() - t0) / 60.0, 2)
    print(f"  Training finished in {train_min} min -> {cand_pt.name}", flush=True)

    # 4. Fast-val gate (842 tiles, ~49s) -> Full forever_test FP32 evaluation
    fast_after = None
    run_full_eval = True
    if fast_base is not None and fast_yaml is not None:
        print(f"[3a/4] FAST-VAL FP32 eval on {fast_val_txt.name} (val_batch={args.val_batch})...", flush=True)
        fast_after = _eval_fp32(cand_pt, fast_yaml, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers)
        fd50 = round(fast_after["map50"] - fast_base["map50"], 5)
        fd95 = round(fast_after["map50_95"] - fast_base["map50_95"], 5)
        print(
            f"  FAST-VAL AFTER:  mAP50={fast_after['map50']:.5f} ({fd50:+.5f}), "
            f"mAP50-95={fast_after['map50_95']:.5f} ({fd95:+.5f}), "
            f"P={fast_after['precision']:.5f}, R={fast_after['recall']:.5f}",
            flush=True,
        )
        if not (fast_after["map50_95"] > fast_base["map50_95"] or fast_after["map50"] > fast_base["map50"]):
            print("  [FAST-VAL HELD] Skipping full 4,197-tile eval.", flush=True)
            run_full_eval = False

    if run_full_eval:
        print(f"[3b/4] Full FP32 eval on {n_val_tiles} forever_test tiles (val_batch={args.val_batch})...", flush=True)
        after = _eval_fp32(cand_pt, yaml_path, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers)
        d50 = round(after["map50"] - base["map50"], 5)
        d95 = round(after["map50_95"] - base["map50_95"], 5)
        print(
            f"  AFTER (FP32):    mAP50={after['map50']:.5f} ({d50:+.5f}), "
            f"mAP50-95={after['map50_95']:.5f} ({d95:+.5f}), "
            f"P={after['precision']:.5f}, R={after['recall']:.5f}",
            flush=True,
        )
        promoted = (after["map50_95"] >= base["map50_95"]) and (after["map50"] >= base["map50"])
    else:
        after = None
        d50 = None
        d95 = None
        promoted = False

    if promoted:
        shutil.copy2(PROMOTED_PT, BACKUP_PT)
        shutil.copy2(cand_pt, PROMOTED_PT)
        BASELINE_JSON.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "weights": str(PROMOTED_PT),
                    "test_file": str(val_all_txt),
                    "precision_mode": "FP32",
                    "metrics": after,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  [PROMOTED] {cand_pt.name} -> {PROMOTED_PT.name} (backup saved, baseline updated)", flush=True)
    elif run_full_eval:
        print(f"  [HELD] Kept existing {PROMOTED_PT.name} (delta mAP50={d50:+.5f}, mAP50-95={d95:+.5f})", flush=True)

    if not args.keep_temp_weights:
        for wp in (last_pt, best_pt):
            if wp.is_file():
                try:
                    wp.unlink()
                except OSError:
                    pass

    total_min = round((time.time() - t0) / 60.0, 2)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_name": run_name,
        "train_pieces": st["active_train_pieces"],
        "train_tiles": n_train_tiles,
        "fraction": args.fraction,
        "val_pieces": st["active_test_pieces"],
        "val_tiles": n_val_tiles,
        "epochs": args.epochs,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "batch": args.batch,
        "val_batch": args.val_batch,
        "fast_val_base": fast_base,
        "fast_val_after": fast_after,
        "baseline_fp32": base,
        "after_fp32": after,
        "delta_map50": d50,
        "delta_map50_95": d95,
        "promoted": promoted,
        "train_min": train_min,
        "total_min": total_min,
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {REPORT_JSON}", flush=True)

    if not args.skip_strict_v2:
        print("[4/4] Running SHA-256 locked 19-page Strict v2 referee...", flush=True)
        sr = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "rsi_adversarial_gate.py"), "--verify-lock", "--eval-pool-strict", "--n-pieces", "10"],
            check=False,
        )
        print(f"Strict v2 referee exit code: {sr.returncode}", flush=True)

    print(f"=== Clean Full-Pool DONE in {total_min} min (promoted={promoted}) ===", flush=True)


if __name__ == "__main__":
    main()
