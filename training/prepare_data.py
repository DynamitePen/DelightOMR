"""training/prepare_data.py — 数据管线唯一入口:转换 → 压缩 → 注册数据集版本。

用法:
    python training/prepare_data.py --name doremi_640 --root data/DoReMi
        --expression-only --max-side 1280
之后:
    python training/train.py --config training/configs/visuallisten_yolo11s.yaml
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.registry import register_dataset, get_dataset  # noqa: E402
from omr.paths import DATA_ROOT  # noqa: E402

PY = ROOT / ".venv" / "Scripts" / "python.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="数据集版本名,如 doremi_640")
    ap.add_argument("--root", default="data/DoReMi", help="DoReMi 根目录")
    ap.add_argument("--expression-only", action="store_true")
    ap.add_argument("--max-side", type=int, default=1280,
                    help="压缩到最大边长(0=不压缩)")
    ap.add_argument("--out-dir", default=None,
                    help="输出目录(默认 D:/omr_data/<name>)")
    args = ap.parse_args()

    out = Path(args.out_dir or str(DATA_ROOT / args.name))
    tmp = out.parent / (args.name + "_fullres")

    # 1) 转换(XML 标注 → YOLO)
    cmd = [str(PY), str(ROOT / "scripts" / "doremi_to_yolo.py"),
           "--root", args.root, "--out", str(tmp)]
    if args.expression_only:
        cmd.append("--expression-only")
    print("[1/2] 转换:", " ".join(cmd[1:4]), "...", flush=True)
    subprocess.run(cmd, check=False)

    # 2) 压缩(可选)
    if args.max_side:
        print("[2/2] 压缩图像...", flush=True)
        subprocess.run([str(PY), str(ROOT / "scripts" / "resize_dataset.py"),
                        "--src", str(tmp), "--dst", str(out),
                        "--max-side", str(args.max_side)], check=False)
    else:
        tmp.rename(out)

    classes = (out / "classes.txt")
    n_classes = len(classes.read_text(encoding="utf-8").strip().split("\n")) \
        if classes.is_file() else 0
    n_train = len((out / "train.txt").read_text(encoding="utf-8").splitlines()) \
        if (out / "train.txt").is_file() else 0

    register_dataset(args.name, str(out), {
        "source": "DoReMi",
        "n_classes": n_classes,
        "n_train": n_train,
        "expression_only": args.expression_only,
        "max_side": args.max_side,
    })
    print(f"数据集版本 [{args.name}] 已注册: {out} | {n_classes} 类 / {n_train} 训练图")


if __name__ == "__main__":
    main()
