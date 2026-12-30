"""sweep_full159_epochs.py — 快速扫描每个 epoch 权重,挑出最佳综合 checkpoint。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_full159 import _eval_dynamics_set, predict_all_pages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--confs", default="0.05,0.10,0.15,0.20,0.25,0.35")
    args = ap.parse_args()

    wdir = Path(args.weights_dir)
    pts = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", "")))
    if (wdir / "best.pt").is_file():
        pts.append(wdir / "best.pt")

    boxes_orig = json.loads((ROOT / "data" / "glyph_testset" / "boxes.json").read_text(encoding="utf-8"))
    boxes_exact = json.loads((ROOT / "data" / "glyph_testset" / "boxes_exact.json").read_text(encoding="utf-8"))
    names = sorted({p["image"] for p in boxes_orig} | {p["image"] for p in boxes_exact})
    confs = [float(c) for c in args.confs.split(",")]
    min_conf = min(confs)

    rows = []
    for pt in pts:
        preds = predict_all_pages(str(pt), names, args.imgsz, min_conf)
        best = None
        for cf in confs:
            ro = _eval_dynamics_set(preds, boxes_orig, cf, tol=100.0)
            re_ = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0)
            rei = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0, use_iou=True)
            # 改用精确真值 boxes_exact.json 选优(不再被旧版 -60px 偏移的 boxes.json 误导!)
            score = 0.35 * re_["pos"]["F1"] + 0.40 * re_["val"]["F1"] + 0.25 * rei["pos"]["F1"]
            if best is None or score > best[0]:
                best = (score, cf, ro, re_, rei)
        sc, cf, ro, re_, rei = best
        print(f"{pt.name:12s} | conf={cf:.2f} | "
              f"orig posF1={ro['pos']['F1']:.3f} valF1={ro['val']['F1']:.3f} (szrR={ro['rare_szr_recall']:.3f}) | "
              f"exact@30 posF1={re_['pos']['F1']:.3f} | IoU@0.5 posF1={rei['pos']['F1']:.3f} | score={sc:.3f}",
              flush=True)
        rows.append((sc, pt.name, cf, ro, re_, rei))

    rows.sort(key=lambda x: -x[0])
    print(f"\n>>> BEST: {rows[0][1]} (conf={rows[0][2]:.2f}, score={rows[0][0]:.3f})")


if __name__ == "__main__":
    main()
