"""兼容入口:实现已移至 omr.evaluate。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.evaluate import *  # noqa: E402,F401,F403
from omr.evaluate import main  # noqa: E402

evaluate_pair = evaluate_page  # 旧名兼容(pipeline 用)

if __name__ == "__main__":
    main()
