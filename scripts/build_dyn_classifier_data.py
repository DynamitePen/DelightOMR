"""构建力度字形值分类器训练数据:从 DoReMi 整字形力度框裁剪字形 + 值标签。

绕过"字母检测+规则组合"(值级召回仅 46% 的瓶颈),直接训练 字形图像 → 力度值。

用法:
    python scripts/build_dyn_classifier_data.py --root data/DoReMi --out data/dyn_cls
输出:
    data/dyn_cls/labels.csv  每行 path,value
    data/dyn_cls/crops/*.png
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doremi_to_yolo import is_per_page_metadata, match_image  # noqa: E402
from omr.io import imread_gray  # noqa: E402
import cv2  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

GLYPH_VALUE = {
    "dynamicPiano": "p", "dynamicPP": "pp", "dynamicPPP": "ppp",
    "dynamicForte": "f", "dynamicFF": "ff", "dynamicFFF": "fff",
    "dynamicMF": "mf", "dynamicMP": "mp", "dynamicSforzato": "sfz",
    "dynamicFortePiano": "fp", "dynamicForzando": "fz",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DoReMi")
    ap.add_argument("--out", default="data/dyn_cls")
    ap.add_argument("--pad", type=int, default=8)
    args = ap.parse_args()

    base = Path(args.root) / "DoReMi_v1" if (Path(args.root) / "DoReMi_v1").is_dir() \
        else Path(args.root)
    meta_dir = base / "Parsed_by_page_omr_xml"
    images_dir = base / "Images"
    out = Path(args.out)
    crops_dir = out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    xmls = sorted(p for p in meta_dir.rglob("*.xml") if is_per_page_metadata(p))
    for xml in xmls:
        img = match_image(xml, images_dir)
        if img is None:
            continue
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        page_img = None  # 懒加载
        for node in root.iter("Node"):
            cls = node.findtext("ClassName") or ""
            if cls not in GLYPH_VALUE:
                continue
            l = int(float(node.findtext("Left") or 0))
            t = int(float(node.findtext("Top") or 0))
            w = int(float(node.findtext("Width") or 0))
            h = int(float(node.findtext("Height") or 0))
            if w < 8 or h < 8:
                continue
            if page_img is None:
                page_img = imread_gray(img)
                if page_img is None:
                    break
            H, W = page_img.shape
            x0, x1 = max(0, l - args.pad), min(W, l + w + args.pad)
            y0, y1 = max(0, t - args.pad), min(H, t + h + args.pad)
            crop = page_img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            value = GLYPH_VALUE[cls]
            stem = f"{img.stem}_{len(rows)}"
            cpath = crops_dir / f"{stem}.png"
            cv2.imwrite(str(cpath), crop)
            rows.append((cpath.name, value))
    (out / "labels.csv").write_text(
        "\n".join(f"{p},{v}" for p, v in rows), encoding="utf-8")
    from collections import Counter
    c = Counter(v for _, v in rows)
    print(f"裁剪 {len(rows)} 个字形 | 类别分布: {dict(sorted(c.items()))}")
    print(f"输出: {out / 'labels.csv'}")


if __name__ == "__main__":
    main()
