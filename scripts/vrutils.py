"""兼容入口:实现已移至 omr.io。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.io import ensure_ascii, make_toolkit, ascii_resource_dir  # noqa: E402,F401
