"""构建域内力度字形数据集:Verovio 渲染 OpenScore .mxl → 抠力度字形 + 值标签。

与评测页同域(Verovio 渲染),解决 DoReMi 训练的 CNN 的域差。
用法:
    python scripts/build_domain_dyn_data.py --n 150 --out data/dyn_cls_domain
"""
import argparse
import csv
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bootstrap_templates as bt  # noqa: E402
from music21 import converter  # noqa: E402
from omr.io import (make_toolkit, ensure_ascii, imread_gray,  # noqa: E402
                    binarize_for_matching, svg_to_png, find_browser)
import cv2  # noqa: E402

VOCAB = {"p", "pp", "ppp", "f", "ff", "fff", "mf", "mp", "sfz", "fp", "fz", "sf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/corpus/OpenScore-Lieder/scores")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="data/dyn_cls_domain")
    ap.add_argument("--scale", type=int, default=120)
    args = ap.parse_args()

    out = Path(args.out)
    crops_dir = out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    tmp = Path(tempfile.mkdtemp(prefix="domain_dyn_"))
    rows = []

    mxl_files = sorted(Path(args.sources).rglob("*.mxl"))[: args.n]
    print(f"处理 {len(mxl_files)} 份 .mxl", flush=True)
    labels_path = out / "labels.csv"
    labels_f = open(labels_path, "w", encoding="utf-8")
    labels_f.write("path,value\n")
    n_crop = 0

    for idx, mxl in enumerate(mxl_files):
        try:
            # mxl → 未压缩 musicxml(ASCII 临时)
            xml = tmp / f"{idx}.musicxml"
            converter.parse(mxl).write("musicxml", xml)
            tk = make_toolkit(args.scale)
            if not tk.loadFile(str(xml)):
                continue
            vals = bt.dynam_values(tk.getMEI())
            if not vals:
                continue
            for page in range(1, tk.getPageCount() + 1):
                svg = tk.renderToSVG(page)
                vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
                if not vb:
                    continue
                svg_w, svg_h = float(vb.group(1)), float(vb.group(2))
                svg_file = tmp / f"{idx}_p{page}.svg"
                svg_file.write_text(svg, encoding="utf-8")
                png = tmp / f"{idx}_p{page}.png"
                if browser is None or not svg_to_png(svg_file, png, browser):
                    continue
                img = imread_gray(png)
                if img is None:
                    continue
                H, W = img.shape
                sx = W / svg_w
                sy = H / svg_h
                for gid, x, y in bt.svg_dynam_boxes(svg):
                    v = (vals.get(gid) or "").strip().lower()
                    if v not in VOCAB:
                        continue
                    crop = bt.crop_tight(img, x * sx, y * sy)
                    if crop is None:
                        continue
                    cpath = crops_dir / f"{idx}_{n_crop}.png"
                    cv2.imwrite(str(cpath), crop)
                    labels_f.write(f"{cpath.name},{v}\n")
                    labels_f.flush()
                    n_crop += 1
        except Exception as e:
            print(f"  [skip] {mxl.name}: {e}", file=sys.stderr, flush=True)
            continue
        if (idx + 1) % 25 == 0:
            print(f"  {idx + 1}/{len(mxl_files)}: 累计 {n_crop} 字形", flush=True)

    labels_f.close()
    print(f"共 {n_crop} 个域内字形")


if __name__ == "__main__":
    main()
