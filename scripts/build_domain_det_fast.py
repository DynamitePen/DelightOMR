from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402
"""快速构建域内检测数据:无浏览器/无栅格化,直接 SVG 锚点 + 定长字母尺寸。

viewBox 21000×29700(A4@120),字母 ~380×420 单位;YOLO 标签按 viewBox 归一化。
用法:
    python scripts/build_domain_det_fast.py --n 2000 --out D:/omr_data/domain_det_fast
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bootstrap_templates as bt  # noqa: E402
from music21 import converter  # noqa: E402
from omr.io import make_toolkit  # noqa: E402

CLASSES = ["dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR"]
CID = {c: i for i, c in enumerate(CLASSES)}
LETTER_CLS = {"p": "dynamicP", "m": "dynamicM", "f": "dynamicF",
              "s": "dynamicS", "z": "dynamicZ", "r": "dynamicR"}
VOCAB = {"p", "pp", "ppp", "f", "ff", "fff", "mf", "mp", "sfz", "fp", "fz", "sf"}
LETTER_W = 380.0   # 字母宽(viewBox 单位)
LETTER_H = 420.0   # 字母高

VB_W, VB_H = 21000.0, 29700.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/corpus/OpenScore-Lieder/scores")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=rstr(DATA_ROOT / "domain_det_fast"))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="domain_det_fast_"))
    train, val = [], []
    npages = 0

    files = sorted(Path(args.sources).rglob("*.mxl"))[: args.n]
    for idx, mxl in enumerate(files):
        try:
            xml = tmp / f"{idx}.musicxml"
            converter.parse(mxl).write("musicxml", xml)
            tk = make_toolkit(120)
            if not tk.loadFile(str(xml)):
                continue
            vals = bt.dynam_values(tk.getMEI())
            if not vals:
                continue
            for page in range(1, tk.getPageCount() + 1):
                svg = tk.renderToSVG(page)
                lines = []
                for gid, x, y in bt.svg_dynam_boxes(svg):
                    v = (vals.get(gid) or "").strip().lower()
                    if v not in VOCAB:
                        continue
                    n = len(v)
                    gw = LETTER_W * n
                    for i, ch in enumerate(v):
                        if ch not in LETTER_CLS:
                            continue
                        cid = CID[LETTER_CLS[ch]]
                        cx = (x + (i + 0.5) * LETTER_W) / VB_W
                        cy = (y + LETTER_H / 2) / VB_H
                        w = LETTER_W / VB_W
                        h = LETTER_H / VB_H
                        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                if not lines:
                    continue
                stem = f"p{npages:05d}"
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines),
                                                             encoding="utf-8")
                (val if npages % 10 == 0 else train).append(f"p{npages:05d}")
                npages += 1
        except Exception:
            continue
        if (idx + 1) % 500 == 0:
            print(f"  {idx + 1}/{len(files)}: {npages} 页有标注", flush=True)

    (out / "classes.txt").write_text("\n".join(CLASSES), encoding="utf-8")
    (out / "train.txt").write_text("\n".join(train), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val), encoding="utf-8")
    print(f"完成: {npages} 页 | train {len(train)} / val {len(val)}")
    print("注意: 无 images(纯标签);训练时需 images 目录,见下一条说明")


if __name__ == "__main__":
    main()
