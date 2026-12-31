"""omr.yolo_boost — 兼容转发桩（维持 SHA-256 锁定 scripts/eval_full159.py 导入）。

核心实现已统一合并至 `omr.dynamics`。
"""
from omr.dynamics import (  # noqa: F401
    _box_iou_and_min_overlap,
    _group_letter_dynamics,
    group_letter_dynamics,
)
