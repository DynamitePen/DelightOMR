"""同域字形检测测试集:从符号源渲染页提取力度记号精确框(MEI xml:id + SVG 坐标)。

用于对比"现有开源模型 vs 我们的模型"在我们自己的域(Verovio 渲染 + 古典源)上的
检测质量——DoReMi val 只能证明合成域能力,这个集证明真实使用域能力。

用法:
    python scripts/build_glyph_testset.py --sources data/eval_sources
        --png-dir data/eval_set/clean120 --out data/glyph_testset
输出:
    data/glyph_testset/boxes.json  每页 [{image, value, x, y, w, h}]
    data/glyph_testset/eval_glyphs.py --models 多模型对比脚本(生成)
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.io import make_toolkit, ensure_ascii, imread_gray  # noqa: E402
import bootstrap_templates as bt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/eval_sources")
    ap.add_argument("--png-dir", default="data/eval_set/clean120")
    ap.add_argument("--out", default="data/glyph_testset")
    ap.add_argument("--filter", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(args.sources).glob("*.xml"))
    if args.filter:
        sources = [s for s in sources if args.filter in s.name]

    all_boxes = []
    for src in sources:
        tk = make_toolkit(120)
        if not tk.loadFile(str(ensure_ascii(src))):
            continue
        vals = bt.dynam_values(tk.getMEI())
        n_pages = tk.getPageCount()
        for pno in range(1, n_pages + 1):
            png = Path(args.png_dir) / f"{src.stem}-p{pno}.png"
            if not png.is_file():
                continue
            img = imread_gray(png)
            H, W = img.shape
            svg = tk.renderToSVG(pno)
            vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
            if not vb:
                continue
            sx = W / float(vb.group(1))
            sy = H / float(vb.group(2))
            boxes = []
            for gid, x, y in bt.svg_dynam_boxes(svg):
                v = vals.get(gid)
                if not v:
                    continue
                boxes.append({"value": v, "cx": round(x * sx), "cy": round(y * sy)})
            if boxes:
                all_boxes.append({"image": png.name, "source": src.name,
                                  "page": pno, "boxes": boxes})
                print(f"  {png.name}: {len(boxes)} 个力度框", flush=True)

    (out / "boxes.json").write_text(
        json.dumps(all_boxes, ensure_ascii=False, indent=2), encoding="utf-8")
    n_glyphs = sum(len(b["boxes"]) for b in all_boxes)
    print(f"\n共 {len(all_boxes)} 页 / {n_glyphs} 个力度字形 → {out / 'boxes.json'}")


if __name__ == "__main__":
    main()
