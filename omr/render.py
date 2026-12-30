"""omr.render — 数据层: 符号源 (MusicXML/MEI/kern) → 高清纯净标准谱面 PNG。

已移除故意退化函数 `degrade()`：退化扫描件/拍照件规整由前端 OCR/图像增强层负责，
本阶段主干专注于清晰高质量乐谱的 98%–99.5% 精确重建。
"""
import sys
import tempfile
from pathlib import Path

from omr.io import load_verovio_data, make_toolkit, svg_to_png

SUPPORTED = {".xml", ".musicxml", ".mei", ".krn", ".mxl"}


def render_source(
    src: Path,
    out_dir: Path,
    scale: int = 120,
    fmt: str = "auto",
) -> list:
    """渲染单源全部页为纯净灰度/白底 PNG; 返回 PNG 路径列表。"""
    from music21 import converter as m21conv
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tk = make_toolkit(scale)
    try:
        tk.setInputFrom(fmt)
    except Exception:
        pass
    if not load_verovio_data(tk, src):
        norm_dir = Path(tempfile.mkdtemp(prefix="mxml_norm_"))
        norm = norm_dir / f"{src.stem}-norm.xml"
        m21conv.parse(src).write("musicxml", norm)
        if not load_verovio_data(tk, norm):
            raise RuntimeError(f"Verovio 无法加载 {src.name}")
    out = []
    n_pages = tk.getPageCount()
    for page in range(1, n_pages + 1):
        stem = src.stem + (f"-p{page}" if n_pages > 1 else "")
        svg_path = out_dir / f"{stem}.svg"
        png_path = out_dir / f"{stem}.png"
        svg_path.write_text(tk.renderToSVG(page), encoding="utf-8")
        if svg_to_png(svg_path, png_path):
            out.append(png_path)
    return out


def main():
    """CLI 兼容入口(原 scripts/render_scores.py)。"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/rendered")
    ap.add_argument("--scale", type=int, default=60)
    args = ap.parse_args()
    src = Path(args.input)
    files = (
        [src] if src.is_file()
        else sorted(p for p in src.rglob("*") if p.suffix.lower() in SUPPORTED)
    )
    total = 0
    for f in files:
        try:
            pngs = render_source(f, Path(args.out), args.scale)
            total += len(pngs)
        except Exception as e:
            print(f"  [warn] 渲染失败 {f.name}: {e}", file=sys.stderr)
    print(f"完成: {total} 张纯净 PNG 输出到 {args.out}")
