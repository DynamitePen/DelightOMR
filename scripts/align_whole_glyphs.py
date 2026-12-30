"""align_whole_glyphs.py — 整字形力度真值受约束神经自对齐工具（彻底替代像素 Mask 切分）。

当外部数据集（如扫描件/手稿）只提供「图片 + 整字形力度大框（label="sfz"/"ff"/"mp"）」而没有
MusicXML 源文件时：
1. 在整字形框外扩 20% 裁剪子图，运行已训好的 1024px 字母级检测模型（dynamicP/M/F/S/Z/R）；
2. 过滤中心落在原框内、经类无关 NMS 的候选字母框，按 cx 从左到右拼出字符串；
3. 严格与外部真值 label 比对：
   - 完全一致 → 输出标准字母级框列表（可直接并入 159 类训练库）；
   - 不一致 → 自动写入 quarantined 列表及详细原因（如 predicted='sf' != expected='sfz'）。

用法:
    python scripts/align_whole_glyphs.py --image page.png --boxes boxes.json --out aligned.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from omr.io import imread_gray  # noqa: E402
from omr.two_stage import _nms_boxes  # noqa: E402

DYN_LETTER_MAP = {
    "dynamicP": "p",
    "dynamicM": "m",
    "dynamicF": "f",
    "dynamicS": "s",
    "dynamicZ": "z",
    "dynamicR": "r",
}


def validate_and_align_candidates(
    whole_box: dict,
    local_preds: list[dict],
    iou_thr: float = 0.45,
) -> tuple[bool, list[dict], dict | None]:
    """给定整字形框和已映射到整图坐标的字母预测框，做约束对齐校验。"""
    wx1, wy1, wx2, wy2 = float(whole_box["x1"]), float(whole_box["y1"]), float(whole_box["x2"]), float(whole_box["y2"])
    expected = str(whole_box.get("label", "")).strip().lower()
    inside = []
    for p in local_preds:
        cls = p.get("cls", "")
        if cls not in DYN_LETTER_MAP:
            continue
        cx = 0.5 * (float(p["x1"]) + float(p["x2"]))
        cy = 0.5 * (float(p["y1"]) + float(p["y2"]))
        if wx1 <= cx <= wx2 and wy1 <= cy <= wy2:
            inside.append(dict(p))

    nmsed = _nms_boxes(inside, iou_thr=iou_thr)
    nmsed.sort(key=lambda d: 0.5 * (d["x1"] + d["x2"]))
    predicted = "".join(DYN_LETTER_MAP[d["cls"]] for d in nmsed)

    if expected and predicted == expected:
        return True, nmsed, None
    return False, [], {
        "whole_box": whole_box,
        "expected": expected,
        "predicted": predicted,
        "n_candidates": len(nmsed),
        "reason": f"predicted='{predicted}' != expected='{expected}'",
    }


def align_whole_glyphs_on_image(
    gray: np.ndarray,
    whole_boxes: list[dict],
    tile_model,
    conf: float = 0.10,
    imgsz: int = 1024,
) -> tuple[list[dict], list[dict]]:
    """对整页图像上所有整字形力度框执行受约束字母对齐，返回 (verified_letters, quarantined)。"""
    H, W = gray.shape[:2]
    img3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
    verified: list[dict] = []
    quarantined: list[dict] = []

    for wb in whole_boxes:
        x1, y1, x2, y2 = float(wb["x1"]), float(wb["y1"]), float(wb["x2"]), float(wb["y2"])
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        pad_x, pad_y = 0.20 * bw, 0.20 * bh
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(W, int(round(x2 + pad_x)))
        cy2 = min(H, int(round(y2 + pad_y)))
        if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
            quarantined.append({"whole_box": wb, "reason": "degenerate_crop"})
            continue

        crop = img3[cy1:cy2, cx1:cx2]
        res = tile_model.predict(crop, conf=conf, imgsz=imgsz, verbose=False)[0]
        local_preds = []
        for b in res.boxes:
            cname = res.names[int(b.cls[0])]
            if cname not in DYN_LETTER_MAP:
                continue
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            local_preds.append({
                "cls": cname,
                "conf": float(b.conf[0]),
                "x1": bx1 + cx1,
                "y1": by1 + cy1,
                "x2": bx2 + cx1,
                "y2": by2 + cy1,
            })

        ok, letters, qrec = validate_and_align_candidates(wb, local_preds)
        if ok:
            verified.extend(letters)
        else:
            quarantined.append(qrec)

    return verified, quarantined


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--boxes", required=True, help="JSON list of {x1,y1,x2,y2,label}")
    ap.add_argument("--weights", default=str(ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"))
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO
    gray = imread_gray(args.image)
    if gray is None:
        raise ValueError(f"无法读取图像: {args.image}")
    whole_boxes = json.loads(Path(args.boxes).read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    verified, quarantined = align_whole_glyphs_on_image(gray, whole_boxes, model, conf=args.conf)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"verified": verified, "quarantined": quarantined}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Aligned: verified_letters={len(verified)}, quarantined={len(quarantined)} -> {out_p}")


if __name__ == "__main__":
    main()
