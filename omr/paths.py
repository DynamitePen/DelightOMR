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

# 7 个核心权重:(HuggingFace 仓库内文件名, 本地目标路径) — 供 download/upload 脚本共享
# 约 625 MB,不进 Git,统一走 HF Hub 分发。
WEIGHT_FILES = [
    ("YOLOv8x_Symbols.pt",
     PROJECT_ROOT / "tools" / "models" / "YOLOv8x_Symbols.pt"),
    ("visuallisten_full159_best.pt",
     PROJECT_ROOT / "data" / "runs" / "visuallisten_full159_best.pt"),
    ("PRAIG__smt-grandstaff.safetensors",
     DATA_ROOT / "smt_weights" / "PRAIG__smt-grandstaff" / "model.safetensors"),
    ("delightomr_v3_next2d_best.pt",
     PROJECT_ROOT / "data" / "runs" / "delightomr_v3_next2d_best.pt"),
    ("delightomr_v25_grand_best.pt",
     PROJECT_ROOT / "data" / "runs" / "delightomr_v25_grand_best.pt"),
    ("delightomr_v25_mega_best.pt",
     PROJECT_ROOT / "data" / "runs" / "delightomr_v25_mega_best.pt"),
    ("delightomr_v2_pro_best.pt",
     PROJECT_ROOT / "data" / "runs" / "delightomr_v2_pro_best.pt"),
    # 推理必需的配套小文件(vocab/stats,否则权重下载了也跑不起来)
    ("v3_next2d/vocab.json", DATA_ROOT / "delightomr_v3_next2d" / "vocab.json"),
    ("v3_next2d/stats.json", DATA_ROOT / "delightomr_v3_next2d" / "stats.json"),
    ("v25_grand/vocab.json", DATA_ROOT / "delightomr_v25_grand" / "vocab.json"),
    ("v25_grand/stats.json", DATA_ROOT / "delightomr_v25_grand" / "stats.json"),
    ("v25_mega/vocab.json", DATA_ROOT / "delightomr_v25_mega" / "vocab.json"),
    ("v25_mega/stats.json", DATA_ROOT / "delightomr_v25_mega" / "stats.json"),
]
