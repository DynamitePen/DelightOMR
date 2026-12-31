"""omr.expression — 表情渲染可插拔接口层（当前默认中性实现，复杂演绎逻辑已延后）。

由于真人演奏存在极大主观演绎空间，本阶段核心目标是先把「图片/PDF → 标准 MusicXML」做到 98%–99.5%；
本文件仅保留最小中性力度映射接口及锁定评测 `omr/evaluate.py` 所需的兼容函数。

TODO(future): 实现可插拔的艺术化演奏渲染器（继承 `ExpressionRenderer`）。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from music21 import converter

from omr.dynamics import ACCENTS, DYNAMIC_LEVELS, LEVEL_VELOCITY
from omr.italian import TEMPO_WORDS  # noqa: F401 — 单一权威速度词表导出

SPECIAL_VELOCITY = {k: v[0] for k, v in ACCENTS.items()}


def velocity_of(dyn_value: str) -> int:
    """标准力度记号 → 中性 MIDI velocity。"""
    v = (dyn_value or "").strip().lower()
    if v in SPECIAL_VELOCITY:
        return SPECIAL_VELOCITY[v]
    if v in DYNAMIC_LEVELS:
        return LEVEL_VELOCITY[DYNAMIC_LEVELS[v]]
    return 80


def resolve_wedge_ends(wedges, dyn_events, total_end):
    """hairpin 终点对齐至下一力度记号 offset（缺省谱面末尾）。"""
    resolved = []
    for start, _end, direction in wedges:
        end = total_end
        for off, _v in dyn_events:
            if off > start + 1e-6:
                end = off
                break
        resolved.append((start, end, direction))
    return resolved


def velocity_profile(dyn_events, wedges, total_end) -> Callable[[float], int]:
    """中性分段线性力度曲线接口：状态力度阶跃保持 + hairpin 区间线性过渡。"""
    marks = sorted((float(o), int(v)) for o, v in dyn_events)
    spans = []
    for start, end, direction in (wedges or []):
        s, e = float(start), max(float(end), float(start) + 1e-6)
        v_s = 80
        for o, v in marks:
            if o <= s:
                v_s = v
            else:
                break
        v_e = next((v for o, v in marks if o >= e - 1e-6), None)
        if v_e is None:
            v_e = min(127, v_s + 16) if direction > 0 else max(25, v_s - 16)
        spans.append((s, e, v_s, v_e))

    def _query(offset: float) -> int:
        off = float(offset)
        for s, e, vs, ve in spans:
            if s <= off <= e:
                t = (off - s) / max(e - s, 1e-6)
                return max(1, min(127, int(round(vs + t * (ve - vs)))))
        val = 80
        for o, v in marks:
            if o <= off:
                val = v
            else:
                break
        return max(1, min(127, val))

    return _query


class ExpressionRenderer:
    """表情渲染器抽象接口（供未来接入可配置/可学习演绎模型）。"""

    def score_to_velocity_profile(self, score) -> Callable[[float], int]:
        raise NotImplementedError

    def render(self, mxl_path: str | Path, out_midi: str | Path) -> Path:
        raise NotImplementedError


class NeutralExpressionRenderer(ExpressionRenderer):
    """最小中性实现：仅按谱面印刷力度 + 线性 hairpin 映射 MIDI 力度，不做主观演奏臆测。"""

    def score_to_velocity_profile(self, score) -> Callable[[float], int]:
        flat = score.flatten()
        els = flat.getElementsByClass("Dynamic") or flat.getElementsByClass("Dynamics")
        dyn_events = []
        for d in els:
            try:
                dyn_events.append((float(d.getOffsetInHierarchy(flat)), velocity_of(d.value)))
            except Exception:
                continue
        dyn_events.sort()
        total_end = float(flat.highestTime) if len(flat) else 0.0
        wedges = []
        for w in flat.getElementsByClass("DynamicWedge"):
            try:
                st = float(w.getOffsetInHierarchy(flat))
                direction = 1 if w.__class__.__name__ == "Crescendo" else -1
                wedges.append((st, total_end, direction))
            except Exception:
                continue
        resolved = resolve_wedge_ends(sorted(wedges), dyn_events, total_end)
        return velocity_profile(dyn_events, resolved, total_end)

    def render(self, mxl_path: str | Path, out_midi: str | Path) -> Path:
        score = converter.parse(str(mxl_path))
        prof = self.score_to_velocity_profile(score)
        flat = score.flatten()
        for n in flat.notes:
            if not n.isRest:
                n.volume.velocity = prof(float(n.getOffsetInHierarchy(flat)))
        out = Path(out_midi)
        out.parent.mkdir(parents=True, exist_ok=True)
        score.write("midi", fp=str(out))
        return out


def render_expressive(
    mxl_path: str | Path,
    out_midi: str | Path,
    renderer: ExpressionRenderer | None = None,
    **_kwargs,
) -> Path:
    """兼容入口：默认走 `NeutralExpressionRenderer`（主观 `priors` 开关已停用，保留 kwargs 兼容）。"""
    r = renderer or NeutralExpressionRenderer()
    return r.render(mxl_path, out_midi)


# ---------------------------------------------------------------------------
# 延后实现的演奏表现损失接口（占位桩，合并自原 omr.odf_loss）
# TODO(future): MusicXML 重建达标且具备独立演奏数据集后，实现具体排序/单调/平滑损失。
# ---------------------------------------------------------------------------

DEFAULT_ODF_COEFFS: dict[str, float] = {
    "spearman": 0.35,
    "direction": 0.30,
    "monotonic": 0.15,
    "smoothness": 0.20,
}


def odf_loss(
    pred,
    target=None,
    pair_idx=None,
    seg_idx=None,
    window_idx=None,
    coeffs: dict | None = None,
):
    """占位接口：返回与 `pred` 同设备/计算图连接的零标量损失。"""
    del target, pair_idx, seg_idx, window_idx, coeffs
    return pred.sum() * 0.0


class ODFLoss:
    """ODF 损失模块接口封装（延迟导入 torch，避免无训练依赖场景额外开销）。"""

    def __init__(self, coeffs: dict | None = None):
        self.coeffs = dict(DEFAULT_ODF_COEFFS)
        if coeffs:
            self.coeffs.update(coeffs)

    def __call__(self, pred, target=None, pair_idx=None, seg_idx=None, window_idx=None):
        return odf_loss(pred, target, pair_idx, seg_idx, window_idx, self.coeffs)
