"""omr.dynamics_vocab — 力度记号权威词典(用户整理 + 标准乐理)。

覆盖:基础等级(pppp–ffff)、局部重音(sf/sfz/fz/rf/fp…)、力度修饰词
(più/meno/subito/poco a poco/molto/assai/quasi/sempre/ma non troppo)、
渐变文字(morendo/perdendosi/smorzando/calando/mancando/al niente)、
隐含强弱表情词(sotto voce/mezza voce/martellato…)、踏板/弱音器(una corda…)。

入口:interpret_dynamic_text(text) → 结构化语义 dict。
"""
import re

DYNAMIC_LEVELS = {
    "pppp": 0, "ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5,
    "f": 6, "ff": 7, "fff": 8, "ffff": 9,
}
LEVEL_VELOCITY = [25, 33, 41, 49, 64, 80, 96, 112, 126, 127]
# 局部重音:记号 → (突强 velocity, 之后是否立刻回落, 回落到的力度等级偏移)
ACCENTS = {
    "sffz": (122, True, 0), "sfz": (112, True, 0), "sf": (112, True, 0),
    "fz": (112, True, 0), "rfz": (100, True, 0), "rf": (100, True, 0),
    "sfp": (112, True, -2), "fp": (96, True, -3), "pf": (80, False, +1),
}
# 渐变文字:(力度方向, 速度倍率)
GRADUAL_WORDS = {
    "morendo": (-1, 0.7), "perdendosi": (-1, 0.75), "smorzando": (-1, 0.8),
    "calando": (-1, 0.85), "mancando": (-1, 0.8), "al niente": (-1, 1.0),
    "niente": (-1, 1.0),
}
# 隐含强弱表情词(力度偏移 velocity、连奏、说明)
EXPRESSION_WORDS = {
    "sotto voce": (-10, True), "mezza voce": (-6, True),
    "martellato": (8, False), "una corda": (-6, True),
    "tre corde": (0, False), "con sordino": (-10, True),
    "senza sordino": (0, False),
}
MODIFIER_WORDS = ("poco a poco", "ma non troppo", "non troppo", "sempre",
                  "quasi", "assai", "molto", "subito", "meno", "più")


def _has(text, word):
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def interpret_dynamic_text(text):
    """力度相关文本 → 语义。无法判定时为 None。"""
    t = (text or "").strip().lower()
    if not t:
        return None
    r = {"raw": text, "level": None, "level_delta": 0, "spike": False,
         "drop_after": False, "spike_vel": None, "return_delta": 0,
         "subito": False, "gradual": None, "vel_scale": 1.0,
         "vel_delta": 0.0, "legato": False, "pedal": None,
         "matched": []}

    # 局部重音
    for w in sorted(ACCENTS, key=len, reverse=True):
        if _has(t, w):
            v, drop, rd = ACCENTS[w]
            r["spike"], r["drop_after"] = True, drop
            r["spike_vel"], r["return_delta"] = v, rd
            r["matched"].append(w)
            break
    # 基础等级(长词优先)
    if not r["spike"]:
        for lvl in sorted(DYNAMIC_LEVELS, key=len, reverse=True):
            if _has(t, lvl):
                r["level"] = lvl
                r["matched"].append(lvl)
                break
    # 修饰词
    if _has(t, "più"):
        r["level_delta"] += 1
        r["matched"].append("più")
    if _has(t, "meno"):
        r["level_delta"] -= 1
        r["matched"].append("meno")
    if _has(t, "subito") or re.search(r"\bsub\.", t):
        r["subito"] = True
        r["matched"].append("subito")
    if _has(t, "poco a poco"):
        r["gradual"] = "slow"
        r["matched"].append("poco a poco")
    if _has(t, "molto"):
        r["vel_scale"] *= 1.15
        r["matched"].append("molto")
    if _has(t, "assai"):
        r["vel_scale"] *= 1.1
        r["matched"].append("assai")
    if _has(t, "ma non troppo") or _has(t, "non troppo"):
        r["vel_scale"] *= 0.92
        r["matched"].append("non troppo")
    # 渐变文字
    for w in sorted(GRADUAL_WORDS, key=len, reverse=True):
        if _has(t, w):
            r["gradual"] = GRADUAL_WORDS[w]
            r["matched"].append(w)
            break
    # 隐含强弱词
    for w in sorted(EXPRESSION_WORDS, key=len, reverse=True):
        if _has(t, w):
            dv, lg = EXPRESSION_WORDS[w]
            r["vel_delta"] += dv
            r["legato"] = r["legato"] or lg
            r["matched"].append(w)
    # 踏板
    if _has(t, "ped") or _has(t, "ped.") or "con ped" in t:
        r["pedal"] = "down"
    if r["spike"] or r["level"] is not None or r["vel_delta"] or r["matched"]:
        return r
    return None


def velocity_for(interp, default=80):
    """语义 → velocity(等级 + 修饰 + 倍率)。"""
    if interp.get("spike"):
        return int(interp["spike_vel"])
    idx = DYNAMIC_LEVELS.get(interp.get("level") or "mf", 5)
    idx = max(0, min(9, idx + interp.get("level_delta", 0)))
    return int(LEVEL_VELOCITY[idx] * interp.get("vel_scale", 1.0)
               + interp.get("vel_delta", 0.0))
