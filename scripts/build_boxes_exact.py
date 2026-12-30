"""build_boxes_exact.py — 用 omr.svg_truth 生成精确的同域力度真值测试集 boxes_exact.json。

不修改原始 data/glyph_testset/boxes.json(保留向后兼容对比)。
同时导出 eval_sources 对应 clean120 页面的完整 159 类 SVG 真值标注(用于全符号评测与代价模型评测)。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.io import ensure_ascii, imread_gray, make_toolkit  # noqa: E402
from omr.svg_truth import extract_annotations, load_classes159  # noqa: E402


def main():
    sources_dir = ROOT / "data" / "eval_sources"
    png_dir = ROOT / "data" / "eval_set" / "clean120"
    out_dir = ROOT / "data" / "glyph_testset"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_lbl_dir = out_dir / "full159_labels"
    full_lbl_dir.mkdir(parents=True, exist_ok=True)

    classes = load_classes159()
    sources = sorted(sources_dir.glob("*.xml"))
    all_dyn_pages = []
    all_full_pages = []

    for src in sources:
        tk = make_toolkit(120)
        if not tk.loadFile(str(ensure_ascii(src))):
            continue
        mei = tk.getMEI()
        n_pages = tk.getPageCount()
        for pno in range(1, n_pages + 1):
            png = png_dir / f"{src.stem}-p{pno}.png"
            if not png.is_file():
                continue
            img = imread_gray(png)
            if img is None:
                continue
            H, W = img.shape
            svg = tk.renderToSVG(pno)
            boxes, dyn_truth = extract_annotations(svg, mei, classes, W, H)

            # 保存完整 159 类标签用于全符号与代价模型评测
            lbl_path = full_lbl_dir / f"{png.stem}.txt"
            lbl_path.write_text(
                "\n".join(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes),
                encoding="utf-8",
            )
            all_full_pages.append({"image": png.name, "source": src.name, "page": pno,
                                   "label": str(lbl_path), "n_boxes": len(boxes)})

            if dyn_truth:
                all_dyn_pages.append({"image": png.name, "source": src.name, "page": pno,
                                      "boxes": dyn_truth})
                print(f"  {png.name}: {len(dyn_truth)} dynamics, {len(boxes)} total symbols", flush=True)

    (out_dir / "boxes_exact.json").write_text(
        json.dumps(all_dyn_pages, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "full159_index.json").write_text(
        json.dumps(all_full_pages, ensure_ascii=False, indent=2), encoding="utf-8")

    n_glyphs = sum(len(p["boxes"]) for p in all_dyn_pages)
    print(f"\n完成 boxes_exact.json: {len(all_dyn_pages)} 页 / {n_glyphs} 个精确力度字形")
    print(f"完成 full159_index.json: {len(all_full_pages)} 页全符号真值 → {full_lbl_dir}")


if __name__ == "__main__":
    main()
