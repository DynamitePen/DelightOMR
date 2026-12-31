"""run_5pct_step.py — 执行 1 步 5% 滚动训练 + 同折配对前后对比测试 + 门禁晋级 + 每 5 步(25%) 方向复盘。

用法:
    python scripts/run_5pct_step.py
    python scripts/run_5pct_step.py --epochs 2 --lr0 4e-5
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
    advance_after_step,
    get_current_paths,
    verify_isolation,
)

PROMOTED_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"
BACKUP_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_prev_backup.pt"
HISTORY_PATH = CYCLES_DIR / "step_history.jsonl"


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _write_step_yaml(step_num: int, train_txt: Path, val_txt: Path) -> Path:
    classes = (DS_ROOT / "classes.txt").read_text(encoding="utf-8").strip().splitlines()
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    yp = CYCLES_DIR / f"dataset_step_{step_num:04d}.yaml"
    yp.write_text(
        f"path: {DS_ROOT.resolve()}\ntrain: {train_txt.resolve()}\nval: {val_txt.resolve()}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return yp


def _eval_map(
    model_pt: Path,
    yaml_path: Path,
    imgsz: int = 1024,
    batch: int = 8,
    workers: int = 4,
    half: bool = True,
) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(model_pt))
    res = m.val(
        data=str(yaml_path),
        imgsz=imgsz,
        rect=True,
        batch=batch,
        workers=workers,
        half=half,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr0", type=float, default=1.2e-5)
    ap.add_argument("--optimizer", type=str, default="AdamW", help="Explicit optimizer (avoid Ultralytics 'auto' overriding lr0!)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--val-batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--train-val", action="store_true", help="Enable Ultralytics internal val during train()")
    ap.add_argument("--no-val-half", action="store_true", help="Disable FP16 during val()")
    ap.add_argument("--eval-full-only", action="store_true", help="Run FP32 eval on full forever_test and exit without advancing cursor")
    ap.add_argument("--keep-step-weights", action="store_true", help="Keep per-step weights/last.pt and best.pt after gating")
    args = ap.parse_args()
    val_half = not args.no_val_half

    # 1. 双重硬锁校验
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_lock.py"), "--verify"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"AUDIT LOCK FAILED:\n{r.stdout}\n{r.stderr}")
        sys.exit(1)
    ok_iso, errs_iso = verify_isolation()
    if not ok_iso:
        print("ISOLATION FAILED:", errs_iso)
        sys.exit(1)
    assert PROMOTED_PT.is_file(), f"Missing promoted weights: {PROMOTED_PT}"

    # 2. 获取当前 5% 训练分片与 5% 测试折
    st, tr_txt, te_txt, all_te_txt = get_current_paths()
    step_num = st["total_steps"] + 1
    if args.eval_full_only:
        print(f"=== Full FP32 Baseline Eval | test={all_te_txt.name} | weights={PROMOTED_PT.name} ===", flush=True)
        yaml_all = _write_step_yaml(step_num, tr_txt, all_te_txt)
        t_eval = time.time()
        res = _eval_map(PROMOTED_PT, yaml_all, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers, half=False)
        out = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "weights": str(PROMOTED_PT),
            "test_file": str(all_te_txt),
            "precision_mode": "FP32",
            "elapsed_sec": round(time.time() - t_eval, 2),
            "metrics": res,
        }
        out_path = CYCLES_DIR / "clean_baseline_fp32.json"
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
        print(f"Saved: {out_path}", flush=True)
        return
    print(f"=== Step {step_num:04d} | train={tr_txt.parent.name}/{tr_txt.name} | test={te_txt.parent.name}/{te_txt.name} ===", flush=True)
    yaml_step = _write_step_yaml(step_num, tr_txt, te_txt)

    # 3. 配对 BEFORE 评测 (同一 5% 测试折)
    t0 = time.time()
    print(f"[1/4] Paired BEFORE eval on current 5% test fold (val_batch={args.val_batch}, half={val_half})...", flush=True)
    before = _eval_map(PROMOTED_PT, yaml_step, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers, half=val_half)
    print(f"  BEFORE: mAP50={before['map50']:.5f}, mAP50-95={before['map50_95']:.5f}, P={before['precision']:.5f}, R={before['recall']:.5f}", flush=True)

    # 4. 5% 训练分片微调 (锁定单分辨率 1024px rect=True, 禁翻转/mosaic; batch=2, nbs=16 防 8GB 显存溢出)
    run_name = f"v3_step_{step_num:04d}"
    print(
        f"[2/4] Training {run_name} ({args.epochs} epochs, lr0={args.lr0}, batch={args.batch}, nbs=16, "
        f"workers={args.workers}, train_val={args.train_val}, imgsz={args.imgsz} rect=True)...",
        flush=True,
    )
    from ultralytics import YOLO
    model = YOLO(str(PROMOTED_PT))
    model.train(
        data=str(yaml_step),
        name=run_name,
        project=str(ROOT / "data" / "runs"),
        exist_ok=True,
        pretrained=True,
        epochs=args.epochs,
        imgsz=args.imgsz,
        rect=True,
        batch=args.batch,
        nbs=16,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.2,
        cos_lr=True,
        warmup_epochs=0.0,
        warmup_bias_lr=0.0,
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
        val=args.train_val,
        cache=False,
        verbose=True,
        plots=False,
    )
    last_pt = ROOT / "data" / "runs" / run_name / "weights" / "last.pt"
    best_pt = ROOT / "data" / "runs" / run_name / "weights" / "best.pt"
    new_pt = best_pt if (args.train_val and best_pt.is_file()) else last_pt
    if not new_pt.is_file() and best_pt.is_file():
        new_pt = best_pt
    if not new_pt.is_file():
        print(f"[ERROR] Missing trained weights: {last_pt} / {best_pt}")
        sys.exit(1)
    del model
    _clear_cuda()

    # 5. 配对 AFTER 评测 (完全相同的 5% 测试折)
    print(f"[3/4] Paired AFTER eval on same 5% test fold ({new_pt.name}, val_batch={args.val_batch}, half={val_half})...", flush=True)
    after = _eval_map(new_pt, yaml_step, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers, half=val_half)
    d50 = round(after["map50"] - before["map50"], 5)
    d95 = round(after["map50_95"] - before["map50_95"], 5)
    print(f"  AFTER:  mAP50={after['map50']:.5f} ({d50:+.5f}), mAP50-95={after['map50_95']:.5f} ({d95:+.5f})", flush=True)

    # 6. 晋级门禁 (严格非回退，防止噪声导致的 mAP50-95 渐进漂移)
    promoted = (after["map50_95"] >= before["map50_95"]) and (after["map50"] >= before["map50"])
    if promoted:
        shutil.copy2(PROMOTED_PT, BACKUP_PT)
        shutil.copy2(new_pt, PROMOTED_PT)
        print(f"  [PROMOTED] {new_pt.name} -> {PROMOTED_PT.name} (backup saved)", flush=True)
    else:
        print(f"  [HELD] Kept existing {PROMOTED_PT.name} (delta mAP50={d50:+.5f}, mAP50-95={d95:+.5f})", flush=True)

    # Auto-clean temporary step weights (keep tiny results.csv / args.yaml) to prevent disk bloat
    if not args.keep_step_weights:
        cleaned = []
        for wp in (last_pt, best_pt):
            if wp.is_file():
                try:
                    wp.unlink()
                    cleaned.append(wp.name)
                except OSError:
                    pass
        if cleaned:
            print(f"  [CLEAN] Removed temporary step weights: {', '.join(cleaned)}", flush=True)

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    rec = {
        "step": step_num,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_shard": f"{tr_txt.parent.name}/{tr_txt.name}",
        "test_fold": f"{te_txt.parent.name}/{te_txt.name}",
        "epochs": args.epochs,
        "lr0": args.lr0,
        "batch": args.batch,
        "val_batch": args.val_batch,
        "workers": args.workers,
        "train_val": args.train_val,
        "before": before,
        "after": after,
        "delta_map50": d50,
        "delta_map50_95": d95,
        "promoted": promoted,
        "elapsed_min": elapsed_min,
        "weights_run": str(new_pt),
    }

    # 7. 推进游标 (每 5 步自动重分组测试集; 每 15 步自动重分组训练集)
    print("[4/4] Advancing rolling cycle cursor...", flush=True)
    new_st = advance_after_step()

    if new_st.get("direction_review_due"):
        print("[MILESTONE] 25% cycle complete (5 steps)! Running full 25% forever_test evaluation (FP32)...", flush=True)
        yaml_all = _write_step_yaml(step_num, tr_txt, all_te_txt)
        full_eval = _eval_map(PROMOTED_PT, yaml_all, imgsz=args.imgsz, batch=args.val_batch, workers=args.workers, half=False)
        rec["full_25pct_eval"] = full_eval
        rec["full_25pct_eval_precision"] = "FP32"
        review_md = CYCLES_DIR / f"direction_review_step_{step_num:04d}.md"
        lines = [
            f"# 5-Step (25%) Direction Review — Step {step_num:04d} (FP32)",
            "",
            f"- Timestamp: `{rec['timestamp']}`",
            f"- Full 25% `forever_test` mAP50 (FP32): **`{full_eval['map50']:.5f}`**",
            f"- Full 25% `forever_test` mAP50-95 (FP32): **`{full_eval['map50_95']:.5f}`**",
            f"- Precision: `{full_eval['precision']:.5f}`, Recall: `{full_eval['recall']:.5f}`",
            f"- Next test cycle: `test_cycle_{new_st['test_cycle_idx']:02d}` (freshly re-grouped)",
            "",
        ]
        review_md.write_text("\n".join(lines), encoding="utf-8")
        print(f"  Full 25% eval saved: {review_md} | mAP50={full_eval['map50']:.5f}", flush=True)

    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"=== Step {step_num:04d} DONE in {elapsed_min} min (promoted={promoted}) ===", flush=True)


if __name__ == "__main__":
    main()
