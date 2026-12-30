"""兼容入口:实现已移至 omr.text。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.text import parse_header, ocr_page, TEMPO_WORDS  # noqa: E402,F401
from omr.text import main as _main  # noqa: E402

if __name__ == "__main__":
    _main()
