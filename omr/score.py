"""omr.score — ODF 综合力度评分:子指标加权组合(线性/多项式/对数),权重可配置。

子指标(均归一化到 [0,1] 或 [0,1] 差值,越大越好):
    spearman_r, dir_consistency, hairpin_mono_rate(待加),
    jump_fidelity = 1 - |hyp_rate - truth_rate|
组合形式:
    linear:   ODF = Σ w_i * m_i
    poly2:    ODF = 线性项 + Σ w_ij * m_i * m_j(交互项,默认同权重)
    log:      对 jump 类数量级大的指标先 log 再线性组合
用法:
    from omr.score import composite_dynamics_score
    odf = composite_dynamics_score(relative_dyn, weights=None, form="linear")
"""
import json
import math
from pathlib import Path

DEFAULT_WEIGHTS = {
    "spearman_r": 0.35,
    "dir_consistency": 0.30,
    "hairpin_mono_rate": 0.15,
    "jump_fidelity": 0.20,
}

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "odf_weights.json"


def _norm(rel: dict):
    """把 relative_dyn 各子指标归一化为 [0,1] 的"越大越好"值。"""
    out = {}
    r = rel.get("spearman_r")
    out["spearman_r"] = max(0.0, min(1.0, (r + 1) / 2)) if r is not None else 0.5
    d = rel.get("dir_consistency")
    out["dir_consistency"] = max(0.0, min(1.0, d)) if d is not None else 0.5
    h = rel.get("hairpin_mono_rate")
    out["hairpin_mono_rate"] = max(0.0, min(1.0, h)) if h is not None else 0.5
    tr = rel.get("truth_large_jump_rate")
    hr = rel.get("hyp_large_jump_rate")
    if tr is not None and hr is not None:
        out["jump_fidelity"] = max(0.0, 1.0 - abs(hr - tr))
    else:
        out["jump_fidelity"] = 0.5
    return out


def composite_dynamics_score(relative_dyn: dict, weights: dict | None = None,
                             form: str = "linear") -> float:
    m = _norm(relative_dyn)
    w = weights or DEFAULT_WEIGHTS
    keys = [k for k in DEFAULT_WEIGHTS if k in m]
    ws = [w.get(k, DEFAULT_WEIGHTS[k]) for k in keys]
    total = sum(ws) or 1.0
    if form == "linear":
        return sum(wi * m[k] for wi, k in zip(ws, keys)) / total
    if form == "poly2":
        linear = sum(wi * m[k] for wi, k in zip(ws, keys)) / total
        inter = 0.0
        n = len(keys)
        for i in range(n):
            for j in range(i + 1, n):
                inter += m[keys[i]] * m[keys[j]]
        inter /= (n * (n - 1) / 2) if n > 1 else 1.0
        return 0.5 * linear + 0.5 * inter
    if form == "log":
        # 对幅度类指标取对数后再线性组合(数量级跨度大时更稳)
        s = 0.0
        for wi, k in zip(ws, keys):
            s += wi * math.log(max(m[k], 1e-6) + 1) / math.log(2)
        return s / total
    raise ValueError(f"未知组合形式: {form}")


def save_weights(weights: dict, path: Path | None = None):
    p = path or _DEFAULT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")


def load_weights(path: Path | None = None) -> dict:
    p = path or _DEFAULT_PATH
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return dict(DEFAULT_WEIGHTS)
