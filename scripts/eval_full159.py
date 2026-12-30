"""eval_full159.py — 多维统一评测: 零样本 vs 旧版 best vs 新版 full-159 模型。

评测 4 个维度:
1. boxes.json (原始, tol=100px): 位置 P/R/F1 + 值 P/R/F1 (常见 vs 稀有 s/z/r 细分);
2. boxes_exact.json (精确 SVG 真值, tol=30px & IoU>=0.5): 位置 + 值 P/R/F1 (量化上游 w/h 交换修复收益);
3. full159_index.json (30 页留出 Verovio 谱面): 全符号逐类 center & IoU@0.5 F1 + 代价模型加权总错误代价;
4. 扫 conf 阈值自动报告最优工作点 (strict / balanced / tolerant)。

用法:
    python scripts/eval_full159.py --models "zeroshot|tools/models/YOLOv8x_Symbols.pt|1280" ...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from omr.cost_model import cost_normalized_score  # noqa: E402
from omr.io import imread_gray  # noqa: E402
from omr.svg_truth import load_classes159  # noqa: E402
from omr.yolo_boost import _group_letter_dynamics  # noqa: E402

KEY_CLASSES = [
    "dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR",
    "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
    "augmentationDot", "tupletBracket", "tuplet3",
    "clefG", "clefF", "keySharp", "keyFlat",
    "accidentalSharp", "accidentalFlat", "accidentalNatural",
    "noteheadBlackOnLine", "noteheadBlackInSpace",
    "noteheadHalfOnLine", "noteheadHalfInSpace",
    "restQuarter", "rest8th", "restHalf", "restWhole",
    "slur", "tie", "barline", "stem", "beam", "brace", "staff",
]


def _box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / ua if ua > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "TP": tp, "FP": fp, "FN": fn}


def _eval_dynamics_set(preds_by_page: dict, pages: list[dict], conf: float,
                       tol: float, use_iou: bool = False, iou_thr: float = 0.5,
                       score_mode: str = "min"):
    pos_tp = pos_fp = pos_fn = 0
    val_tp = val_fp = val_fn = 0
    rare_tp = rare_fn = 0
    com_tp = com_fn = 0

    for page in pages:
        img_name = page["image"]
        truths = page["boxes"]
        raw_boxes = preds_by_page.get(img_name, [])
        letters = [
            (cls, cf, x1, y1, x2, y2, 0.5 * (x1 + x2), 0.5 * (y1 + y2))
            for cls, cf, x1, y1, x2, y2 in raw_boxes
            if cf >= conf and cls.startswith("dynamic") and "Hairpin" not in cls
        ]
        glyphs = _group_letter_dynamics(letters, {}, score_mode=score_mode)
        dets = [
            (g["value"], g["x"] + g["w"] / 2, g["y"],
             (g["x"], g["y1"], g["x"] + g["w"], g["y2"]))
            for g in glyphs
        ]

        # Position match
        used_p = [False] * len(dets)
        for t in truths:
            hit = False
            for i, (_v, cx, cy, dbb) in enumerate(dets):
                if used_p[i]:
                    continue
                if use_iou and "x1" in t:
                    tbb = (t["x1"], t["y1"], t["x2"], t["y2"])
                    ok = _box_iou(dbb, tbb) >= iou_thr
                else:
                    ok = ((cx - t["cx"]) ** 2 + (cy - t["cy"]) ** 2) ** 0.5 < tol
                if ok:
                    used_p[i] = True
                    hit = True
                    break
            if hit:
                pos_tp += 1
            else:
                pos_fn += 1
        pos_fp += sum(1 for u in used_p if not u)

        # Value match
        used_v = [False] * len(dets)
        for t in truths:
            tv = t["value"].strip().lower()
            is_rare = any(ch in tv for ch in ("s", "z", "r"))
            hit = False
            for i, (dv, cx, cy, dbb) in enumerate(dets):
                if used_v[i] or dv != tv:
                    continue
                if use_iou and "x1" in t:
                    tbb = (t["x1"], t["y1"], t["x2"], t["y2"])
                    ok = _box_iou(dbb, tbb) >= iou_thr
                else:
                    ok = ((cx - t["cx"]) ** 2 + (cy - t["cy"]) ** 2) ** 0.5 < tol
                if ok:
                    used_v[i] = True
                    hit = True
                    break
            if hit:
                val_tp += 1
                if is_rare:
                    rare_tp += 1
                else:
                    com_tp += 1
            else:
                val_fn += 1
                if is_rare:
                    rare_fn += 1
                else:
                    com_fn += 1
        val_fp += sum(1 for u in used_v if not u)

    return {
        "pos": _prf(pos_tp, pos_fp, pos_fn),
        "val": _prf(val_tp, val_fp, val_fn),
        "common_recall": round(com_tp / max(com_tp + com_fn, 1), 4),
        "rare_szr_recall": round(rare_tp / max(rare_tp + rare_fn, 1), 4),
    }


def _eval_full_symbols(preds_by_page: dict, full_pages: list[dict],
                       classes: list[str], conf: float, center_tol: float = 25.0):
    ctr_stats = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    iou_stats = defaultdict(lambda: [0, 0, 0])
    n_notes_truth = 0
    png_dir = ROOT / "data" / "eval_set" / "clean120"

    for p in full_pages:
        img_name = p["image"]
        img_path = png_dir / img_name
        if not img_path.is_file():
            continue
        img = imread_gray(img_path)
        if img is None:
            continue
        H, W = img.shape
        truth_by_cls = defaultdict(list)
        for line in Path(p["label"]).read_text(encoding="utf-8").strip().splitlines():
            if not line:
                continue
            cid_s, cx_s, cy_s, w_s, h_s = line.split()
            cname = classes[int(cid_s)]
            cx, cy, bw, bh = float(cx_s) * W, float(cy_s) * H, float(w_s) * W, float(h_s) * H
            truth_by_cls[cname].append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, cx, cy))
            if cname.startswith("notehead"):
                n_notes_truth += 1

        det_by_cls = defaultdict(list)
        for cname, cf, x1, y1, x2, y2 in preds_by_page.get(img_name, []):
            if cf >= conf:
                det_by_cls[cname].append((x1, y1, x2, y2, 0.5 * (x1 + x2), 0.5 * (y1 + y2)))

        all_cls = set(truth_by_cls) | set(det_by_cls)
        for cname in all_cls:
            ts = truth_by_cls.get(cname, [])
            ds = det_by_cls.get(cname, [])
            tol = 60.0 if ("Hairpin" in cname or cname in ("slur", "tie", "staff", "brace")) else center_tol

            # center match
            used = [False] * len(ds)
            tp = 0
            for t in ts:
                for i, d in enumerate(ds):
                    if not used[i] and ((d[4] - t[4]) ** 2 + (d[5] - t[5]) ** 2) ** 0.5 <= tol:
                        used[i] = True
                        tp += 1
                        break
            ctr_stats[cname][0] += tp
            ctr_stats[cname][1] += sum(1 for u in used if not u)
            ctr_stats[cname][2] += len(ts) - tp

            # IoU@0.5 match
            used2 = [False] * len(ds)
            tp2 = 0
            for t in ts:
                for i, d in enumerate(ds):
                    if not used2[i] and _box_iou(t[:4], d[:4]) >= 0.5:
                        used2[i] = True
                        tp2 += 1
                        break
            iou_stats[cname][0] += tp2
            iou_stats[cname][1] += sum(1 for u in used2 if not u)
            iou_stats[cname][2] += len(ts) - tp2

    per_cls = {}
    err_ctr = {}
    err_iou = {}
    for c in KEY_CLASSES:
        ct = ctr_stats[c]
        io = iou_stats[c]
        if ct[0] + ct[2] > 0 or ct[1] > 0:
            per_cls[c] = {
                "truth": ct[0] + ct[2],
                "center": _prf(ct[0], ct[1], ct[2]),
                "iou50": _prf(io[0], io[1], io[2]),
            }
            err_ctr[c] = (ct[2], ct[1])
            err_iou[c] = (io[2], io[1])

    cost_ctr, _ = cost_normalized_score(err_ctr, n_notes=max(n_notes_truth, 1))
    cost_iou, _ = cost_normalized_score(err_iou, n_notes=max(n_notes_truth, 1))
    return {
        "n_notes_truth": n_notes_truth,
        "cost_per_100_notes_center": cost_ctr,
        "cost_per_100_notes_iou50": cost_iou,
        "per_class": per_cls,
    }


def predict_all_pages(weights: str, img_names: list[str], imgsz: int, min_conf: float) -> dict:
    model = YOLO(weights)
    png_dir = ROOT / "data" / "eval_set" / "clean120"
    preds = {}
    for name in img_names:
        p = png_dir / name
        if not p.is_file():
            continue
        gray = imread_gray(p)
        if gray is None:
            continue
        img3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        r = model.predict(img3, conf=min_conf, imgsz=imgsz, verbose=False, max_det=2500)[0]
        rows = []
        for b in r.boxes:
            cname = r.names[int(b.cls[0])]
            cf = float(b.conf[0])
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            rows.append((cname, cf, x1, y1, x2, y2))
        preds[name] = rows
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name|weights|imgsz")
    ap.add_argument("--confs", default="0.03,0.05,0.10,0.15,0.20,0.25,0.35,0.45")
    ap.add_argument("--full-conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(ROOT / "data" / "glyph_testset" / "eval_full159_report.json"))
    args = ap.parse_args()

    classes = load_classes159()
    boxes_orig = json.loads((ROOT / "data" / "glyph_testset" / "boxes.json").read_text(encoding="utf-8"))
    boxes_exact = json.loads((ROOT / "data" / "glyph_testset" / "boxes_exact.json").read_text(encoding="utf-8"))
    full_index = json.loads((ROOT / "data" / "glyph_testset" / "full159_index.json").read_text(encoding="utf-8"))
    confs = [float(c) for c in args.confs.split(",")]
    min_conf = min(confs + [args.full_conf])

    all_img_names = sorted({p["image"] for p in boxes_orig} | {p["image"] for p in boxes_exact} | {p["image"] for p in full_index})
    report = {}

    for spec in args.models:
        name, weights, imgsz_s = spec.split("|")
        imgsz = int(imgsz_s)
        print(f"\n==================== {name} (imgsz={imgsz}) ====================", flush=True)
        preds = predict_all_pages(weights, all_img_names, imgsz, min_conf)

        # 1. Sweep conf on boxes.json & boxes_exact.json
        best_orig = None
        best_exact_ctr = None
        best_exact_iou = None
        sweep = {}
        for cf in confs:
            ro = _eval_dynamics_set(preds, boxes_orig, cf, tol=100.0, use_iou=False)
            rec = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0, use_iou=False)
            rei = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0, use_iou=True, iou_thr=0.5)
            sweep[str(cf)] = {"orig_100": ro, "exact_30": rec, "exact_iou50": rei}
            if best_orig is None or ro["pos"]["F1"] > best_orig[1]["pos"]["F1"]:
                best_orig = (cf, ro)
            if best_exact_ctr is None or rec["pos"]["F1"] > best_exact_ctr[1]["pos"]["F1"]:
                best_exact_ctr = (cf, rec)
            if best_exact_iou is None or rei["pos"]["F1"] > best_exact_iou[1]["pos"]["F1"]:
                best_exact_iou = (cf, rei)

        print(f"  [boxes.json tol=100]  best conf={best_orig[0]:.2f} | "
              f"pos F1={best_orig[1]['pos']['F1']:.3f} (P={best_orig[1]['pos']['P']:.3f}, R={best_orig[1]['pos']['R']:.3f}) | "
              f"val F1={best_orig[1]['val']['F1']:.3f} (com_R={best_orig[1]['common_recall']:.3f}, szr_R={best_orig[1]['rare_szr_recall']:.3f})")
        print(f"  [boxes_exact tol=30]  best conf={best_exact_ctr[0]:.2f} | "
              f"pos F1={best_exact_ctr[1]['pos']['F1']:.3f} (P={best_exact_ctr[1]['pos']['P']:.3f}, R={best_exact_ctr[1]['pos']['R']:.3f}) | "
              f"val F1={best_exact_ctr[1]['val']['F1']:.3f} (com_R={best_exact_ctr[1]['common_recall']:.3f}, szr_R={best_exact_ctr[1]['rare_szr_recall']:.3f})")
        print(f"  [boxes_exact IoU@0.5] best conf={best_exact_iou[0]:.2f} | "
              f"pos F1={best_exact_iou[1]['pos']['F1']:.3f} | val F1={best_exact_iou[1]['val']['F1']:.3f}")

        # 2. Full-symbol & cost model at args.full_conf
        fs = _eval_full_symbols(preds, full_index, classes, conf=args.full_conf)
        print(f"  [full159 @conf={args.full_conf:.2f}] cost/100notes center={fs['cost_per_100_notes_center']:.1f}, iou50={fs['cost_per_100_notes_iou50']:.1f}")
        for cname in ["dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR",
                      "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
                      "augmentationDot", "tupletBracket", "tuplet3",
                      "clefG", "clefF", "accidentalSharp", "accidentalFlat", "accidentalNatural",
                      "noteheadBlackOnLine", "noteheadBlackInSpace", "restQuarter", "slur", "tie", "barline", "brace", "staff"]:
            if cname in fs["per_class"]:
                d = fs["per_class"][cname]
                print(f"    {cname:26s} n={d['truth']:4d} | ctrF1={d['center']['F1']:.3f} (R={d['center']['R']:.3f}) | iou50F1={d['iou50']['F1']:.3f}")

        report[name] = {
            "weights": weights,
            "imgsz": imgsz,
            "best_orig_100": {"conf": best_orig[0], **best_orig[1]},
            "best_exact_30": {"conf": best_exact_ctr[0], **best_exact_ctr[1]},
            "best_exact_iou50": {"conf": best_exact_iou[0], **best_exact_iou[1]},
            "full159": fs,
            "sweep": sweep,
        }

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report → {args.out}")


if __name__ == "__main__":
    main()
