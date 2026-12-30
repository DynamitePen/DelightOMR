"""omr.yolo_boost — 已精简的兼容转发桩（维持 SHA-256 锁定 scripts/eval_full159.py 导入）。

核心字母级力度分组实现已迁至 `omr.dynamics_grouping`。
"""
from omr.dynamics_grouping import (  # noqa: F401
    _box_iou_and_min_overlap,
    _group_letter_dynamics,
    group_letter_dynamics,
)
