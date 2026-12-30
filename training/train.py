"""training/train.py — 训练唯一入口(配置驱动,可回退/可复现)。

用法:
    python training/train.py --config training/configs/visuallisten_yolo11s.yaml
    python training/train.py --config training/configs/visuallisten_yolov8x_ft.yaml
    python training/train.py --list                      # 历史实验与最佳权重
    python training/train.py --rollback doremi_640       # 查看某数据版本历史最佳
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.registry import (register_experiment, list_experiments,  # noqa: E402
                               best_weights, get_dataset)
from training.registry import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="训练配置 yaml")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rollback", default=None, help="数据版本名,查历史最佳权重")
    args = ap.parse_args()

    if args.list:
        rows = list_experiments()
        print(f"{'实验':34s} {'最佳mAP50':>10s} {'数据版本':>14s} 权重")
        for name, m, w, dv in rows:
            print(f"{name:34s} {str(m):>10s} {str(dv):>14s} {w}")
        return
    if args.rollback:
        name, meta = best_weights(args.rollback) or (None, None)
        if name:
            print(f"数据版本 [{args.rollback}] 历史最佳: {name}")
            print(json_meta(meta))
        else:
            print(f"数据版本 [{args.rollback}] 无实验记录")
        return

    if not args.config:
        ap.error("需要 --config 或 --list/--rollback")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds = get_dataset(cfg["data_version"])
    if ds is None:
        print(f"[error] 数据集版本未注册: {cfg['data_version']}"
              f"(先跑 training/prepare_data.py)")
        sys.exit(1)

    from ultralytics import YOLO
    # 数据集 yaml(支持可选 val_file, 如 val_fast.txt 用于训练期快速监控，不覆盖默认 dataset.yaml)
    data_dir = Path(ds["path"])
    classes = (data_dir / "classes.txt").read_text(encoding="utf-8").strip().split("\n")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    val_file = cfg.get("val_file", "val.txt")
    yaml_name = "dataset.yaml" if val_file == "val.txt" else f"dataset_{Path(val_file).stem}.yaml"
    yaml_path = data_dir / yaml_name
    yaml_path.write_text(
        f"path: {data_dir.resolve()}\ntrain: train.txt\nval: {val_file}\nnames:\n{names}\n",
        encoding="utf-8")

    model = YOLO(cfg["model"])
    project = str(ROOT / "data" / "runs")
    t0 = time.time()

    # 特殊键由本脚本处理;其余全部透传给 ultralytics model.train()
    special = {"data_version", "model", "name", "val_file"}
    train_kwargs = {k: v for k, v in cfg.items() if k not in special}
    train_kwargs["name"] = cfg["name"]
    train_kwargs.setdefault("project", project)
    train_kwargs.setdefault("exist_ok", True)
    train_kwargs.setdefault("pretrained", True)
    train_kwargs.setdefault("verbose", True)

    results = model.train(data=str(yaml_path), **train_kwargs)

    run_dir = Path(project) / cfg["name"]
    best_pt = run_dir / "weights" / "best.pt"
    best_map = None
    results_csv = run_dir / "results.csv"
    if results_csv.is_file():
        import csv
        with results_csv.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            vals = []
            for row in reader:
                clean = {k.strip(): v.strip() for k, v in row.items() if k is not None}
                m = clean.get("metrics/mAP50(B)")
                if m is not None and m != "":
                    try:
                        vals.append(float(m))
                    except ValueError:
                        pass
            best_map = max(vals, default=None)

    register_experiment(cfg["name"], {
        "config": Path(args.config).name,
        "data_version": cfg["data_version"],
        "model": cfg["model"],
        "weights": str(best_pt),
        "best_map50": round(best_map, 4) if best_map is not None else None,
        "epochs": cfg.get("epochs"), "imgsz": cfg.get("imgsz"),
        "hours": round((time.time() - t0) / 3600, 2),
    })
    print(f"完成: {cfg['name']} | best mAP50 = {best_map} | {best_pt}")


def json_meta(meta):
    return "\n".join(f"  {k}: {v}" for k, v in meta.items())


if __name__ == "__main__":
    main()
