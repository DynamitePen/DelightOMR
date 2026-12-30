"""omr.recognize — VisualListen 统一识别入口（自动调度图像 / 矢量 PDF 双通道）。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGE1_PT = ROOT / "data" / "runs" / "visuallisten_full159_best.pt"
DEFAULT_STAGE2_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"


def recognize(
    src_path: str | Path,
    out_mxl: str | Path,
    full_weights: str | Path | None = None,
    tile_weights: str | Path | None = None,
    dpi: int = 300,
) -> dict:
    """识别单张谱面图片或 PDF 并输出标准 MusicXML。

    - `.pdf` 自动走 `omr.two_stage.recognize_pdf_to_musicxml`（PyMuPDF 连续灰度 + 精确矢量谱线双通道）。
    - 位图图像走 `omr.two_stage.recognize_two_stage_to_musicxml`（640→1024px 两级检测 + 重建）。
    """
    src = Path(src_path)
    out = Path(out_mxl)
    fw = Path(full_weights or DEFAULT_STAGE1_PT)
    tw = Path(tile_weights or DEFAULT_STAGE2_PT)
    if src.suffix.lower() == ".pdf":
        from omr.two_stage import recognize_pdf_to_musicxml
        return recognize_pdf_to_musicxml(src, out, fw, tw, dpi=dpi)
    from omr.two_stage import recognize_two_stage_to_musicxml
    return recognize_two_stage_to_musicxml(src, out, fw, tw)


def recognize_to_dir(
    src_path: str | Path,
    out_dir: str | Path,
    full_weights: str | Path | None = None,
    tile_weights: str | Path | None = None,
    dpi: int = 300,
) -> Path | None:
    """识别并把 `<stem>.musicxml` 写入 `out_dir`，返回输出文件路径（失败返回 None）。"""
    src = Path(src_path)
    out_mxl = Path(out_dir) / f"{src.stem}.musicxml"
    recognize(src, out_mxl, full_weights=full_weights, tile_weights=tile_weights, dpi=dpi)
    return out_mxl if out_mxl.is_file() else None


def run_audiveris(*args, **kwargs):
    """兼容桩：仅维持 SHA-256 锁定 `omr/evaluate.py` 的导入，Audiveris 后端已退役。"""
    raise RuntimeError("Audiveris retired; use omr.recognize.recognize")
