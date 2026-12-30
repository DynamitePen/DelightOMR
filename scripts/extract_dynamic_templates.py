"""从 DoReMi 标注自动裁剪力度字形模板(零训练、数据驱动)。

对 Parsed_by_page_omr_xml 中 class 以 dynamic 开头的对象,从对应图像裁剪小图,
保存到 data/templates/<class>/ 供 cv_dynamics.py 模板匹配使用。

用法:
    python scripts/extract_dynamic_templates.py --root data/DoReMi --out data/templates [--max-per-class 20]
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


def parse_page(xml_path: Path):
    try:
        root = ET.parse(xml_path).getroot()
        page = root if root.tag == "Page" else root.find("Page")
        out = []
        for node in page.findall("Nodes/Node"):
            cls = node.findtext("ClassName")
            if cls and cls.startswith("dynamic") and cls != "dynamicText":
                t = int(float(node.findtext("Top")))
                l = int(float(node.findtext("Left")))
                w = int(float(node.findtext("Width")))
                h = int(float(node.findtext("Height")))
                out.append((cls, l, t, w, h))
        return out
    except ET.ParseError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DoReMi")
    ap.add_argument("--out", default="data/templates")
    ap.add_argument("--max-per-class", type=int, default=25)
    args = ap.parse_args()

    root = Path(args.root)
    base = root / "DoReMi_v1" if (root / "DoReMi_v1").is_dir() else root
    meta_dir = base / "Parsed_by_page_omr_xml"
    images_dir = base / "Images"
    out = Path(args.out)

    counts = {}
    for xml in sorted(meta_dir.glob("*.xml")):
        nodes = parse_page(xml)
        if not nodes:
            continue
        body = xml.name[len("Parsed_"):]
        score = body.split("-layout-")[0]
        pg = int(body.rsplit("_Page_", 1)[1].split(".")[0])
        img_path = images_dir / f"{score}-{pg:03d}.png"
        if not img_path.is_file():
            continue
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8),
                           cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        for cls, l, t, w, h in nodes:
            if counts.get(cls, 0) >= args.max_per_class:
                continue
            pad = 3
            crop = img[max(0, t - pad):t + h + pad, max(0, l - pad):l + w + pad]
            if crop.size == 0:
                continue
            d = out / cls
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{counts.get(cls, 0):03d}.png"), crop)
            counts[cls] = counts.get(cls, 0) + 1

    print("模板提取完成:")
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n} 张")
    print(f"输出: {out}")


if __name__ == "__main__":
    main()
