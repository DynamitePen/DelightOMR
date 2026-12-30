"""结构/易漏符号检测评测(DoReMi 标注域):附点/三连音/小节线/拍号/连线等。

DoReMi 的 OMR 标注与零样本 159 类同名,可直接测零样本检测这些"小而易漏"符号。
用法:
    python scripts/eval_structure_detection.py --root data/DoReMi --n 200
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from doremi_to_yolo import is_per_page_metadata, match_image, parse_page  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
import cv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from omr.io import imread_gray  # noqa: E402

TARGET = ("augmentationDot", "tuplet", "barline", "timeSig", "slur", "tie", "stem")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DoReMi")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tol", type=int, default=40)
    args = ap.parse_args()

    base = Path(args.root) / "DoReMi_v1" if (Path(args.root) / "DoReMi_v1").is_dir() \
        else Path(args.root)
    meta_dir = base / "Parsed_by_page_omr_xml"
    images_dir = base / "Images"
    model = YOLO("tools/models/YOLOv8x_Symbols.pt")

    truth_by_class = defaultdict(int)
    hit_by_class = defaultdict(int)
    total_det = Counter()
    npages = 0

    xmls = sorted(p for p in meta_dir.rglob("*.xml") if is_per_page_metadata(p))[: args.n]
    for xml in xmls:
        img = match_image(xml, images_dir)
        if img is None:
            continue
        nodes = parse_page(xml)
        truth = [(c, l, t, w, h) for c, l, t, w, h in nodes
                 if any(c.startswith(k) for k in TARGET)]
        if not truth:
            continue
        page_img = imread_gray(img)
        if page_img is None:
            continue
        page_img3 = cv2.cvtColor(page_img, cv2.COLOR_GRAY2BGR)
        r = model.predict(page_img3, conf=0.25, imgsz=1280, verbose=False)[0]
        names = r.names
        dets = []
        for b in r.boxes:
            n = names[int(b.cls[0])]
            if not any(k.lower() in n.lower() for k in TARGET):
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            dets.append((n, (x1 + x2) / 2, (y1 + y2) / 2))
            total_det[n] += 1
        for c, l, t, w, h in truth:
            truth_by_class[c] += 1
            cx, cy = l + w / 2, t + h / 2
            if any(((dx - cx) ** 2 + (dy - cy) ** 2) ** 0.5 < args.tol
                   and (c.lower() in dname.lower() or dname.lower() in c.lower())
                   for dname, dx, dy in dets):
                hit_by_class[c] += 1
        npages += 1

    print(f"评测 {npages} 页 | 容差 {args.tol}px")
    for c in sorted(truth_by_class, key=lambda c: -truth_by_class[c]):
        t = truth_by_class[c]
        h = hit_by_class[c]
        print(f"  {c:28s} 真值 {t:5d} | 命中 {h:5d} | 召回 {h / t:.3f}")


if __name__ == "__main__":
    main()
