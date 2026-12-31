"""omr.paths — 项目路径统一入口(环境变量可覆盖,消除硬编码绝对路径)。

用法:
    from omr.paths import PROJECT_ROOT, DATA_ROOT, WEIGHTS_ROOT

环境变量:
    OMR_HOME     项目根目录(默认 = 本模块上级目录,即仓库根)
    OMR_DATA     训练/数据根(默认 D:/omr_data)
    OMR_WEIGHTS  模型权重目录(默认 <OMR_DATA>/weights)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("OMR_HOME", Path(__file__).resolve().parent.parent))
DATA_ROOT = Path(os.environ.get("OMR_DATA", "D:/omr_data"))
WEIGHTS_ROOT = Path(os.environ.get("OMR_WEIGHTS", str(DATA_ROOT / "weights")))
