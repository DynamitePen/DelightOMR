"""兼容入口:实现已移至 omr.render。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.render import render_source, degrade, SUPPORTED  # noqa: E402,F401
from omr.render import main  # noqa: E402

if __name__ == "__main__":
    main()
