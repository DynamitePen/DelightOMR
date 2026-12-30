"""门控扫描:零样本 YOLOv8x_Symbols 上扫 conf 阈值 + 字母组合,找最优工作点。

值级匹配:检测到的组合力度值(pp/mf/sfz…)+ 位置(100px)都对才算命中。
用法:
    python scripts/sweep_gate.py --testset data/glyph_testset/boxes.json
        --weights tools/models/YOLOv8x_Symbols.pt --out data/glyph_testset/gate_sweep.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omr.yolo_boost import _group_letter_dynamics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="data/glyph_testset/boxes.json")
    ap.add_argument("--weights", default="tools/models/YOLOv8x_Symbols.pt")
    ap.add_argument("--out", default="data/glyph_testset/gate_sweep.json")
    ap.add_argument("--tol", type=int, default=100)
    ap.add_argument("--confs", default="0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO
    from omr.io import imread_gray

    data = json.loads(Path(args.testset).read_text(encoding="utf-8"))
    confs = [float(c) for c in args.confs.split(",")]
    model = YOLO(args.weights)

    # 预载图像与真值
    pages = []
    for page in data:
        png = Path("data/eval_set/clean120") / page["image"]
        if not png.is_file():
            continue
        img = imread_gray(png)
        pages.append((img, page["boxes"]))

    results = {}
    for conf in confs:
        tp = fp = fn = 0
        for img, boxes in pages:
            img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            r = model.predict(img3, conf=conf, imgsz=1280, verbose=False)[0]
            names = r.names
            letters = []
            for b in r.boxes:
                n = names[int(b.cls[0])]
                if not n.startswith("dynamic") or "Hairpin" in n:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                letters.append((n, float(b.conf[0]), x1, y1, x2, y2,
                                (x1 + x2) / 2, (y1 + y2) / 2))
            glyphs = _group_letter_dynamics(letters, names)
            # 中心@100px:正确的度量口径(真值锚点与字形中心的偏移 ~50-100px)
            dets = [(g["value"], g["x"] + g["w"] / 2, g["y"]) for g in glyphs]
            used = [False] * len(dets)
            for t in boxes:
                hit = False
                for i, (v, x1, y1) in enumerate(dets):
                    if used[i]:
                        continue
                    d = ((x1 - t["cx"]) ** 2 + (y1 - t["cy"]) ** 2) ** 0.5
                    if d < args.tol and v == t["value"]:
                        used[i] = True
                        hit = True
                        break
                tp += hit
                fn += (not hit)
            fp += sum(1 for u in used if not u)
        p = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0
        results[conf] = {"P": round(p, 3), "R": round(rec, 3), "F1": round(f1, 3),
                         "TP": tp, "FP": fp, "FN": fn}
        print(f"conf={conf:.2f}: P={p:.3f} R={rec:.3f} F1={f1:.3f} "
              f"(TP {tp} FP {fp} FN {fn})", flush=True)

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
