"""train_beam_obb.py — 训练 DelightOMR YOLOv8s-OBB 平行四边形符杠检测器。

特性:
- 严守音乐符号几何安全增广宪章: rect=True, fliplr=0, flipud=0, mosaic=0, mixup=0, degrees=0, erasing=0;
- 支持 --wait-for-script 自动排队等待前台/后台另一 GPU 训练脚本(如 train_v25_grand.py)完成后无缝开训，
  彻底杜绝 8GB RTX 5060 显存争抢;
- 产出 D:/OMR-乐谱识别-项目/data/runs/delightomr_beam_obb_best.pt 与 train_report.json。
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = Path(rstr(DATA_ROOT / r"beam_obb_v1\data.yaml"))
OUT_CKPT = ROOT / "data" / "runs" / "delightomr_beam_obb_best.pt"
OUT_REPORT = Path(rstr(DATA_ROOT / r"beam_obb_v1\train_report.json"))


def _script_is_running(needle: str) -> bool:
    if not needle:
        return False
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            f"Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
            f"Where-Object {{ $_.CommandLine -like '*{needle}*' -and $_.ProcessId -ne {os.getpid()} }} | "
            f"Select-Object -ExpandProperty ProcessId"
        ),
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        return bool(out)
    except Exception:
        return False


def _wait_until_free(script_name: str, poll_sec: int = 30) -> None:
    if not script_name:
        return
    waited = 0
    while _script_is_running(script_name):
        if waited == 0 or waited % 300 == 0:
            print(f"[QUEUE] Waiting for {script_name} to release GPU (waited {waited}s)...", flush=True)
        time.sleep(poll_sec)
        waited += poll_sec
    if waited > 0:
        print(f"[QUEUE] {script_name} exited after {waited}s! Cooling 5s before starting Beam-OBB...", flush=True)
        time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=str(DATA_YAML))
    ap.add_argument("--model", type=str, default="yolov8s-obb.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--wait-for-script", type=str, default="")
    ap.add_argument("--project", type=str, default=str(ROOT / "data" / "runs"))
    ap.add_argument("--name", type=str, default="delightomr_beam_obb_v1")
    args = ap.parse_args()

    _wait_until_free(args.wait_for_script, poll_sec=30)

    from ultralytics import YOLO

    t0 = time.time()
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[WARN] Could not load {args.model} ({e}); falling back to yolov8s-obb.yaml", flush=True)
        model = YOLO("yolov8s-obb.yaml")

    print(
        f"Training Beam-OBB | data={args.data} | imgsz={args.imgsz} | epochs={args.epochs} | "
        f"batch={args.batch} | lr0={args.lr0} | workers={args.workers}",
        flush=True,
    )
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=0,
        amp=True,
        rect=True,
        optimizer="AdamW",
        lr0=args.lr0,
        cos_lr=True,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        erasing=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.15,
        scale=0.15,
        translate=0.05,
        auto_augment=None,
        project=args.project,
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    best_src = Path(args.project) / args.name / "weights" / "best.pt"
    if best_src.is_file():
        OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, OUT_CKPT)
        print(f"Copied BEST Beam-OBB weights -> {OUT_CKPT}", flush=True)

    metrics = {}
    rd = getattr(results, "results_dict", None)
    if isinstance(rd, dict):
        metrics = {k: round(float(v), 5) for k, v in rd.items() if isinstance(v, (int, float))}

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "best_ckpt": str(OUT_CKPT),
        "metrics": metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== BEAM-OBB TRAINING DONE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
