"""omr.cost_model_v2 — 修复全部 3 处命名/权重/误报缺陷的 T0–T6 级联代价模型。

相比 v1 `omr/cost_model.py` 的三大修复:
1. 精确匹配 159 类实际名称（`keySharp/keyFlat/keyNatural` → T0, `timeSig*`/`barline` → T1）；
2. 分档配置 `(fn_cost, fp_cost, val_cost)`，误报假谱号/假升降号/假小节线按同级破坏半径重罚，不再一律五折；
3. 输出 `T0..T6` 分档错误统计、`cost_per_100_notes`、`health_score` (0–100%) 以及灾难级 `t0_t1_catastrophic` 计数。
"""
from __future__ import annotations

# (tier, fn_cost, fp_cost, val_cost, substrings_lower)
TIER_RULES: tuple[tuple[str, float, float, float, tuple[str, ...]], ...] = (
    ("T0", 10.0, 10.0, 8.0, ("clef", "keysharp", "keyflat", "keynatural", "keysignature")),
    ("T1", 6.0, 6.0, 4.0, ("timesig", "timesignature", "barline")),
    ("T2", 4.0, 4.0, 2.5, ("accidental", "ottava")),
    ("T3", 2.5, 2.0, 1.5, ("augmentationdot", "tuplet", "beam", "flag")),
    ("T4", 1.5, 1.2, 1.0, ("notehead", "rest")),
    (
        "T5",
        1.0,
        0.8,
        0.5,
        ("dynamic", "hairpin", "slur", "tie", "artic", "fermata", "ornament", "pedal"),
    ),
    ("T6", 0.5, 0.3, 0.3, ("stem", "ledgerline", "brace", "staff")),
)

ALL_TIERS = ("T0", "T1", "T2", "T3", "T4", "T5", "T6")


def tier_of(cls: str) -> tuple[str, float, float, float]:
    """符号类 → (档位, fn代价, fp代价, 值错代价)；未知类默认 T4。"""
    cl = cls.lower()
    for tier, w_fn, w_fp, w_val, keys in TIER_RULES:
        if any(k in cl for k in keys):
            return tier, w_fn, w_fp, w_val
    return "T4", 1.5, 1.2, 1.0


def score_symbol_errors(
    per_class_counts: dict[str, int] | None,
    per_class_errors: dict[str, tuple[int, int]],
    value_errors: dict[str, int] | None = None,
    n_notes: int | None = None,
) -> dict:
    """按 T0–T6 级联代价计算总代价、每百音符修谱代价与 0–100% 健康分。"""
    tier_errors = {
        t: {"fn": 0, "fp": 0, "val": 0, "cost": 0.0, "classes": {}}
        for t in ALL_TIERS
    }
    total_cost = 0.0
    max_possible = 0.0

    # 若提供了真值计数，用其计算健康分归一化分母；否则回退至 n_notes * T4 基准
    if per_class_counts:
        for cls, cnt in per_class_counts.items():
            if cnt <= 0:
                continue
            _t, w_fn, _w_fp, _w_val = tier_of(cls)
            max_possible += cnt * w_fn

    val_map = value_errors or {}
    all_classes = set(per_class_errors.keys()) | set(val_map.keys())
    for cls in sorted(all_classes):
        tier, w_fn, w_fp, w_val = tier_of(cls)
        fn, fp = per_class_errors.get(cls, (0, 0))
        ve = int(val_map.get(cls, 0))
        c = w_fn * fn + w_fp * fp + w_val * ve
        total_cost += c
        te = tier_errors[tier]
        te["fn"] += int(fn)
        te["fp"] += int(fp)
        te["val"] += ve
        te["cost"] = round(te["cost"] + c, 2)
        if fn or fp or ve:
            te["classes"][cls] = {"fn": int(fn), "fp": int(fp), "val": ve, "cost": round(c, 2)}

    if max_possible <= 0.0:
        eff_notes = max(int(n_notes or 1), 1)
        max_possible = eff_notes * 1.5  # T4 单音符头基准

    health_score = max(0.0, min(100.0, 100.0 * (1.0 - total_cost / max(max_possible, 1.0))))
    cost_per_100 = (total_cost / max(int(n_notes or 1), 1)) * 100.0 if n_notes else total_cost
    t0_err = tier_errors["T0"]["fn"] + tier_errors["T0"]["fp"] + tier_errors["T0"]["val"]
    t1_err = tier_errors["T1"]["fn"] + tier_errors["T1"]["fp"] + tier_errors["T1"]["val"]

    return {
        "total_cost": round(total_cost, 2),
        "cost_per_100_notes": round(cost_per_100, 2),
        "health_score": round(health_score, 3),
        "t0_errors": int(t0_err),
        "t1_errors": int(t1_err),
        "t0_t1_catastrophic": int(t0_err + t1_err),
        "tier_errors": tier_errors,
    }
