"""omr.odf_loss — 延后实现的演奏表现损失接口（占位桩）。

当前阶段聚焦「图片/PDF → 标准 MusicXML」98%–99.5% 识别准确率；
针对主观演奏响度曲线的 ODF 可微损失已暂缓，仅保留统一接口便于未来重新接入。

TODO(future): 当 MusicXML 重建达标且构建好独立演奏数据集后，再实现具体排序/单调/平滑损失。
"""
from __future__ import annotations

import torch
from torch import nn

DEFAULT_COEFFS = {
    "spearman": 0.35,
    "direction": 0.30,
    "monotonic": 0.15,
    "smoothness": 0.20,
}


def odf_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    pair_idx=None,
    seg_idx=None,
    window_idx=None,
    coeffs: dict | None = None,
) -> torch.Tensor:
    """占位接口：返回与 `pred` 同设备/计算图连接的零标量损失。"""
    del target, pair_idx, seg_idx, window_idx, coeffs
    return pred.sum() * 0.0


class ODFLoss(nn.Module):
    """ODF 损失模块接口封装（当前为空操作占位）。"""

    def __init__(self, coeffs: dict | None = None):
        super().__init__()
        self.coeffs = dict(DEFAULT_COEFFS)
        if coeffs:
            self.coeffs.update(coeffs)

    def forward(self, pred, target, pair_idx=None, seg_idx=None, window_idx=None):
        return odf_loss(pred, target, pair_idx, seg_idx, window_idx, self.coeffs)
