from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402
"""数据集图像压缩:max_side=1280 JPEG + 复制 labels + 绝对路径 train/val。

多进程(8 workers)处理 DoReMi 大 PNG(300DPI A4),解决训练数据装载瓶颈。
用法:
    python scripts/resize_dataset.py --src D:/omr_data/doremi_yolo_exp --dst D:/omr_data/doremi_yolo_640
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2


def resize_one(args):
    src_img, dst_img, max_side = args
    try:
        img = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False
        h, w = img.shape
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst_img.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=rstr(DATA_ROOT / "doremi_yolo_exp"))
    ap.add_argument("--dst", default=rstr(DATA_ROOT / "doremi_yolo_640"))
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    imgs = sorted((src / "images").glob("*.png"))
    tasks = [(p, dst / "images" / p.name, args.max_side) for p in imgs]
    print(f"压缩 {len(tasks)} 张图…")
    with Pool(args.workers) as pool:
        ok = sum(pool.imap_unordered(resize_one, tasks, chunksize=16))
    print(f"完成 {ok}/{len(tasks)}")

    # labels + classes + dataset.yaml
    for lbl in (src / "labels").glob("*.txt"):
        (dst / "labels" / lbl.name).write_text(lbl.read_text(encoding="utf-8"),
                                               encoding="utf-8")
    (dst / "classes.txt").write_text((src / "classes.txt").read_text(encoding="utf-8"),
                                     encoding="utf-8")

    def abs_lines(name):
        lines = (src / name).read_text(encoding="utf-8").splitlines()
        out = []
        for l in lines:
            stem = Path(l).stem
            out.append(str((dst / "images" / f"{stem}.jpg").resolve()))
        return "\n".join(out)

    (dst / "train.txt").write_text(abs_lines("train.txt"), encoding="utf-8")
    (dst / "val.txt").write_text(abs_lines("val.txt"), encoding="utf-8")

    classes = (dst / "classes.txt").read_text(encoding="utf-8").strip().split("\n")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (dst / "dataset.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names}\n",
        encoding="utf-8")
    print(f"输出: {dst}")


if __name__ == "__main__":
    main()
