from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402
"""分块构建域内检测数据 + 统一生成 dataset 文件。

每次调 build_domain_det_data.py 处理一段(新进程,浏览器崩溃只丢一段);
全部完成后按 labels 目录生成 train/val/dataset.yaml(绝对路径)。
用法:
    python scripts/build_domain_det_chunks.py --total 2000 --chunk 300 --out D:/omr_data/domain_det_full
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--out", default=rstr(DATA_ROOT / "domain_det_full"))
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    for s in range(args.start, args.total, args.chunk):
        print(f"[chunk] files {s}..{s + args.chunk}", flush=True)
        r = subprocess.run(
            [str(PY), str(ROOT / "scripts" / "build_domain_det_data.py"),
             "--start", str(s), "--n", str(args.chunk), "--out", str(out)],
            capture_output=True, text=True, timeout=7200)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else
              f"rc={r.returncode}", flush=True)

    # 生成 train/val/dataset.yaml
    imgs = sorted((out / "images").glob("*.png"))
    cls = ["dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR"]
    (out / "classes.txt").write_text("\n".join(cls), encoding="utf-8")
    train, val = [], []
    for i, p in enumerate(imgs):
        (val if i % 10 == 0 else train).append(str(p.resolve()))
    (out / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val), encoding="utf-8")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(cls))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n",
        encoding="utf-8")
    print(f"全部完成: {len(imgs)} 页 | train {len(train)} / val {len(val)}")


if __name__ == "__main__":
    main()
