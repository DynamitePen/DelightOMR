"""omr.dynamics — 力度记号统一模块（字母级框分组 + 权威词典 + MIDI 力度语义）。

合并自原 `omr.dynamics_grouping` 与 `omr.dynamics_vocab`，作为全项目唯一权威力度定义源。
"""
from __future__ import annotations

import re

DYNAMIC_LEVELS: dict[str, int] = {
    "pppp": 0, "ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5,
    "f": 6, "ff": 7, "fff": 8, "ffff": 9,
}
LEVEL_VELOCITY: list[int] = [25, 33, 41, 49, 64, 80, 96, 112, 126, 127]

# 局部重音: 记号 -> (突强 velocity, 之后是否立刻回落, 回落到的力度等级偏移)
ACCENTS: dict[str, tuple[int, bool, int]] = {
    "sffz": (122, True, 0), "sfz": (112, True, 0), "sf": (112, True, 0),
    "fffz": (126, True, 0), "ffz": (122, True, 0), "fz": (112, True, 0),
    "rfz": (100, True, 0), "rf": (100, True, 0),
    "sffp": (122, True, -2), "sfpp": (112, True, -3), "sfzp": (116, True, -2),
    "sfp": (112, True, -2), "ffp": (118, True, -3), "fp": (96, True, -3),
    "pf": (80, False, +1),
}

# 渐变文字: (力度方向, 速度倍率)
GRADUAL_WORDS: dict[str, tuple[int, float]] = {
    "morendo": (-1, 0.7), "perdendosi": (-1, 0.75), "smorzando": (-1, 0.8),
    "calando": (-1, 0.85), "mancando": (-1, 0.8), "al niente": (-1, 1.0),
    "niente": (-1, 1.0),
}

# 隐含强弱表情词: (力度偏移 velocity, 是否连奏)
EXPRESSION_WORDS: dict[str, tuple[int, bool]] = {
    "sotto voce": (-10, True), "mezza voce": (-6, True),
    "martellato": (8, False), "una corda": (-6, True),
    "tre corde": (0, False), "con sordino": (-10, True),
    "senza sordino": (0, False),
}

MODIFIER_WORDS: tuple[str, ...] = (
    "poco a poco", "ma non troppo", "non troppo", "sempre",
    "quasi", "assai", "molto", "subito", "meno", "più",
)

_DYNAMIC_LETTERS: dict[str, str] = {
    "dynamicP": "p", "dynamicM": "m", "dynamicF": "f",
    "dynamicS": "s", "dynamicZ": "z", "dynamicR": "r",
}

_VALID_DYNAMIC_GROUPS: dict[str, str] = {
    k: k for k in (
        "ppppp", "pppp", "ppp", "pp", "p", "mp", "mf",
        "f", "ff", "fff", "ffff", "fffff",
        "fp", "pf", "ffp",
        "sf", "sfz", "sff", "sffz",
        "sfp", "sffp", "sfpp", "sfzp",
        "fz", "ffz", "fffz",
        "rf", "rfz",
    )
}


def _box_iou_and_min_overlap(a, b) -> tuple[float, float]:
    x1, y1, x2, y2 = a[2], a[3], a[4], a[5]
    bx1, by1, bx2, by2 = b[2], b[3], b[4], b[5]
    ix = max(0.0, min(x2, bx2) - max(x1, bx1))
    iy = max(0.0, min(y2, by2) - max(y1, by1))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0, 0.0
    aa = max(0.0, (x2 - x1) * (y2 - y1))
    ba = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = aa + ba - inter
    iou = inter / union if union > 0 else 0.0
    min_ov = inter / min(aa, ba) if min(aa, ba) > 0 else 0.0
    return iou, min_ov


def group_letter_dynamics(
    boxes,
    names=None,
    y_tol: float | None = None,
    gap_ratio: float = 1.1,
    iou_nms: float = 0.45,
    score_mode: str = "min",
    skip_nms: bool = False,
) -> list[dict]:
    """将字母级力度框 (P/M/F/S/Z/R) 聚合成标准组合力度记号 (pp/mf/ff/ffz/sfz…)。

    三步:
    1) 类无关 IoU NMS（防止同位置不同字母重复框被拼成 fp/ff/pp）;
    2) 按 cy 聚类成行（默认 y_tol 自适应为 max(20, 0.8 * 中位框高)）;
    3) 行内按 cx 贪心分组，允许紧排斜体重叠至 -0.60 * 单字母宽，同时用 cx 间距防止同框误并。
    """
    del names
    letters = [b for b in boxes if b[0] in _DYNAMIC_LETTERS]
    if not letters:
        return []

    if not skip_nms:
        letters.sort(key=lambda b: -b[1])
        kept = []
        for cand in letters:
            if any(_box_iou_and_min_overlap(cand, k)[0] > iou_nms for k in kept):
                continue
            kept.append(cand)
        letters = kept
        if not letters:
            return []

    heights = sorted(max(1.0, b[5] - b[3]) for b in letters)
    med_h = heights[len(heights) // 2]
    eff_y_tol = max(20.0, 0.8 * med_h) if y_tol is None else y_tol

    letters.sort(key=lambda b: b[7])
    rows = [[letters[0]]]
    for b in letters[1:]:
        if b[7] - rows[-1][-1][7] <= eff_y_tol:
            rows[-1].append(b)
        else:
            rows.append([b])

    groups = []
    for row in rows:
        row.sort(key=lambda b: b[6])
        cur = None
        for name, conf, x1, y1, x2, y2, cx, _cy in row:
            if cur is not None:
                gap = x1 - cur["x2"]
                letter_w = max((x2 - x1), cur["last_w"], 12.0)
                if (
                    -0.60 * letter_w <= gap <= gap_ratio * letter_w
                    and cx > cur["last_cx"] + 0.18 * letter_w
                ):
                    cur["x1"] = min(cur["x1"], x1)
                    cur["x2"] = max(cur["x2"], x2)
                    cur["y1"] = min(cur["y1"], y1)
                    cur["y2"] = max(cur["y2"], y2)
                    cur["last_w"] = max(x2 - x1, 1.0)
                    cur["last_cx"] = cx
                    cur["text"] += _DYNAMIC_LETTERS[name]
                    cur["confs"].append(conf)
                    continue
            cur = {
                "x1": x1, "x2": x2, "y1": y1, "y2": y2,
                "last_w": max(x2 - x1, 1.0), "last_cx": cx,
                "text": _DYNAMIC_LETTERS[name], "confs": [conf],
            }
            groups.append(cur)

    out = []
    for g in groups:
        val = _VALID_DYNAMIC_GROUPS.get(g["text"])
        if not val:
            continue
        confs = g["confs"]
        if score_mode == "geomean":
            prod = 1.0
            for c in confs:
                prod *= max(c, 1e-9)
            score = prod ** (1.0 / len(confs))
        else:
            score = min(confs)
        out.append({
            "value": val,
            "x": g["x1"], "w": g["x2"] - g["x1"],
            "y1": g["y1"], "y2": g["y2"],
            "y": 0.5 * (g["y1"] + g["y2"]),
            "h": g["y2"] - g["y1"],
            "score": score,
        })
    return out


# 兼容锁定评测脚本 scripts/eval_full159.py (经由 omr.yolo_boost 转发)
_group_letter_dynamics = group_letter_dynamics


def _has_word(text: str, word: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def interpret_dynamic_text(text: str) -> dict | None:
    """解析力度相关文本为结构化语义 dict；无法判定时返回 None。"""
    t = (text or "").strip().lower()
    if not t:
        return None
    r = {
        "raw": text, "level": None, "level_delta": 0, "spike": False,
        "drop_after": False, "spike_vel": None, "return_delta": 0,
        "subito": False, "gradual": None, "vel_scale": 1.0,
        "vel_delta": 0.0, "legato": False, "pedal": None, "matched": [],
    }
    for w in sorted(ACCENTS, key=len, reverse=True):
        if _has_word(t, w):
            v, drop, rd = ACCENTS[w]
            r["spike"], r["drop_after"] = True, drop
            r["spike_vel"], r["return_delta"] = v, rd
            r["matched"].append(w)
            break
    if not r["spike"]:
        for lvl in sorted(DYNAMIC_LEVELS, key=len, reverse=True):
            if _has_word(t, lvl):
                r["level"] = lvl
                r["matched"].append(lvl)
                break
    if _has_word(t, "più"):
        r["level_delta"] += 1
        r["matched"].append("più")
    if _has_word(t, "meno"):
        r["level_delta"] -= 1
        r["matched"].append("meno")
    if _has_word(t, "subito") or re.search(r"\bsub\.", t):
        r["subito"] = True
        r["matched"].append("subito")
    if _has_word(t, "poco a poco"):
        r["gradual"] = "slow"
        r["matched"].append("poco a poco")
    if _has_word(t, "molto"):
        r["vel_scale"] *= 1.15
        r["matched"].append("molto")
    if _has_word(t, "assai"):
        r["vel_scale"] *= 1.1
        r["matched"].append("assai")
    if _has_word(t, "ma non troppo") or _has_word(t, "non troppo"):
        r["vel_scale"] *= 0.92
        r["matched"].append("non troppo")
    for w in sorted(GRADUAL_WORDS, key=len, reverse=True):
        if _has_word(t, w):
            r["gradual"] = GRADUAL_WORDS[w]
            r["matched"].append(w)
            break
    for w in sorted(EXPRESSION_WORDS, key=len, reverse=True):
        if _has_word(t, w):
            dv, lg = EXPRESSION_WORDS[w]
            r["vel_delta"] += dv
            r["legato"] = r["legato"] or lg
            r["matched"].append(w)
            break
    if _has_word(t, "ped") or _has_word(t, "ped.") or "con ped" in t:
        r["pedal"] = "down"
    if r["spike"] or r["level"] is not None or r["vel_delta"] or r["matched"]:
        return r
    return None


def velocity_for_dynamic(interp: dict, default: int = 80) -> int:
    """将 `interpret_dynamic_text` 语义映射为 MIDI velocity。"""
    del default
    if interp.get("spike"):
        return int(interp["spike_vel"])
    idx = DYNAMIC_LEVELS.get(interp.get("level") or "mf", 5)
    idx = max(0, min(9, idx + interp.get("level_delta", 0)))
    return int(LEVEL_VELOCITY[idx] * interp.get("vel_scale", 1.0) + interp.get("vel_delta", 0.0))


velocity_for = velocity_for_dynamic
