"""omr — VisualListen 乐谱识别核心包（两级 1024px 视觉检测 + 矢量 PDF 双通道 + 几何 MusicXML 重建）。

公共接口(按作用分组):
    输入/渲染:  omr.io.imread_gray / load_verovio_data / svg_to_png
    双通道识别: omr.recognize.recognize / omr.two_stage / omr.vector_pdf.extract_pdf_pages_with_vectors
    重建/分组:  omr.reconstruct / omr.dynamics_grouping.group_letter_dynamics
    表情渲染:   omr.expression.render_expressive(MusicXML → 带表情 MIDI)
    文字层:     omr.text.ocr_page / parse_header(BPM/调号/标题)
    信息清单:   omr.inventory.inventory / preview
    评测协议:   omr.evaluate.evaluate_page / compute_metrics
"""
from omr.io import (  # noqa: F401
    imread_gray, png_size, ensure_ascii, make_toolkit,
    load_verovio_data, svg_to_png, svg_size,
)
from omr.recognize import recognize, recognize_to_dir  # noqa: F401
from omr.dynamics_grouping import group_letter_dynamics, _group_letter_dynamics  # noqa: F401
from omr.vector_pdf import extract_pdf_pages_with_vectors  # noqa: F401
from omr.expression import (  # noqa: F401
    velocity_of, velocity_profile, render_expressive, TEMPO_WORDS,
)
from omr.text import ocr_page, parse_header  # noqa: F401
from omr.inventory import inventory, preview  # noqa: F401
from omr.evaluate import evaluate_page, compute_metrics  # noqa: F401

__all__ = [
    "imread_gray", "png_size", "ensure_ascii", "make_toolkit", "load_verovio_data",
    "svg_to_png", "svg_size",
    "recognize", "recognize_to_dir",
    "group_letter_dynamics", "_group_letter_dynamics",
    "extract_pdf_pages_with_vectors",
    "velocity_of", "velocity_profile", "render_expressive", "TEMPO_WORDS",
    "ocr_page", "parse_header",
    "inventory", "preview",
    "evaluate_page", "compute_metrics",
]
