"""兼容入口:实现已移至 omr.inventory。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.inventory import inventory, preview, main  # noqa: E402,F401

if __name__ == "__main__":
    main()
