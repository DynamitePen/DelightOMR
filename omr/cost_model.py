"""omr/cost_model — OMR 错误代价模型(级联加权评测)。

记谱法是上下文系统:不同符号的识别错误,代价(级联影响范围)天差地别。
现有 F1/mAP 每符号一票,忽略代价差异。本模块给每类符号配"级联权重",
输出代价加权的识别质量分,弥补这一空白。

权重依据(见 docs/14):
- 调号/谱号 → 全谱重读音高(灾难,10x);
- 临时升降号 → 同小节后续同音名全错(Fig.6 传播,5x);
- 拍号 → 全曲节奏格(4x);附点/三连音 → 时值语义(3x);
- 连线/延音线/渐强渐弱 → 一段/乐句(2x);
- 音符头/符尾/符杠 → 单音/时值(1x);符干方向 → 声部(0.5x)。
"""
import json

# 每类符号的"错误传播范围"权重(相对单音符头=1.0)
SYMBOL_COST = {
    "keySignature": 10.0,
    "clef": 10.0,
    "accidental": 5.0,
    "timeSignature": 4.0,
    "augmentationDot": 3.0,
    "tuplet": 3.0,
    "tupletBracket": 3.0,
    "hairpin": 2.0,
    "dynamicCrescendoHairpin": 2.0,
    "dynamicDiminuendoHairpin": 2.0,
    "slur": 2.0,
    "tie": 2.0,
    "notehead": 1.0,
    "flag": 1.0,
    "beam": 1.0,
    "rest": 1.0,
    "dynamic": 1.0,
    "stem": 0.5,
    "barline": 0.5,
}

# 动态记号的值错 vs 位置漏:值错 = 找对了位置但读错值(代价减半)
VALUE_ERROR_FACTOR = 0.5


def cost_of(cls: str) -> float:
    """符号类 → 错误权重;未知类默认 1.0。"""
    for key, w in SYMBOL_COST.items():
        if key.lower() in cls.lower():
            return w
    return 1.0


def cost_weighted_errors(per_class_errors: dict, value_errors: dict | None = None):
    """→ (总代价, 明细)。per_class_errors = {class: (FN, FP)};value_errors = {class: N}。"""
    total = 0.0
    detail = {}
    for cls, (fn, fp) in per_class_errors.items():
        w = cost_of(cls)
        # 漏检(fn)全价;误报(fp)半价(误报通常是"把别的当成它",影响小于漏检)
        cost = w * fn + 0.5 * w * fp
        detail[cls] = {"weight": w, "fn": fn, "fp": fp, "cost": round(cost, 1)}
        total += cost
    if value_errors:
        for cls, n in value_errors.items():
            w = cost_of(cls)
            c = VALUE_ERROR_FACTOR * w * n
            detail.setdefault(cls, {})
            detail[cls]["value_cost"] = round(detail[cls].get("value_cost", 0.0) + c, 1)
            total += c
    return round(total, 1), detail


def cost_normalized_score(per_class_errors, value_errors=None, n_notes=None):
    """把代价归一化为"每 100 音符的错误代价"(跨谱面可比)。"""
    total, detail = cost_weighted_errors(per_class_errors, value_errors)
    if n_notes:
        return round(total / n_notes * 100, 2), detail
    return total, detail


def summary(per_class_errors, value_errors=None, n_notes=None):
    return {"total_cost": cost_weighted_errors(per_class_errors, value_errors)[0],
            "detail": cost_weighted_errors(per_class_errors, value_errors)[1]}


def operating_points(pr_curve):
    """双轨评测:从精度-召回前沿选工作点(对应两类下游消费者)。

    pr_curve: [(P, R)] 按阈值从松到紧。
    返回:
      - tolerant(大模型吃海量数据,可容忍错):召回最高的工作点;
      - strict(单人用户看一首,零容错):精度最高的工作点;
      - balanced(均衡):F1 最大。
    """
    if not pr_curve:
        return {}
    def f1(p, r):
        return 2 * p * r / (p + r) if p + r else 0.0
    tolerant = max(pr_curve, key=lambda x: x[1])
    strict = max(pr_curve, key=lambda x: x[0])
    balanced = max(pr_curve, key=lambda x: f1(*x))
    return {
        "tolerant_llm": {"P": tolerant[0], "R": tolerant[1], "F1": round(f1(*tolerant), 3)},
        "strict_user": {"P": strict[0], "R": strict[1], "F1": round(f1(*strict), 3)},
        "balanced": {"P": balanced[0], "R": balanced[1], "F1": round(f1(*balanced), 3)},
    }
