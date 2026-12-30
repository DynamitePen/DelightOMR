"""omr.italian — 意大利语音乐术语语义层(完整复刻:基础词 × 修饰词 × 表情词,可组合)。

三层设计:
    1. 速度基础词:largo → prestissimo,映射到 BPM;
    2. 修饰词:molto / poco / assai / non troppo / quasi / più / meno / sempre / subito,
       对速度或力度做倍率修正(可组合:"Molto allegro"、"Allegro non troppo");
    3. 表情词:dolce / espressivo / cantabile / con brio … 映射到力度偏移与连奏倾向。

入口:interpret_italian(text) → {"tempo_scale": float, "velocity_delta": float,
      "legato": bool, "matched": [词列表]}
"""
import re

# ---------- 1. 速度基础词 ----------
TEMPO_WORDS = {
    "grave": 40, "largo": 50, "lento": 55, "adagio": 66,
    "adagietto": 72, "andante": 76, "andantino": 84,
    "moderato": 96, "allegretto": 108, "allegro": 132,
    "animato": 136, "agitato": 132, "vivace": 160,
    "vivo": 160, "presto": 184, "prestissimo": 208,
    "sostenuto": 84, "mosso": 132,
}

# ---------- 2. 修饰词 ----------
# (速度倍率, 力度倍率, 是否连奏倾向)
MODIFIERS = {
    "molto": (1.15, 1.1), "assai": (1.1, 1.05),
    "poco": (0.9, 0.9), "non troppo": (0.9, 0.95),
    "un poco": (0.92, 0.92), "più": (1.1, 1.05),
    "meno": (0.88, 0.9), "quasi": (1.0, 1.0),
    "sempre": (1.0, 1.0), "subito": (1.0, 0.7),
    "molto meno": (0.75, 0.85), "poco a poco": (1.0, 1.05),
}

# ---------- 3. 表情词 ----------
# (力度偏移 velocity, 连奏倾向 bool)
EXPRESSION_WORDS = {
    "dolce": (-4, True), "espressivo": (3, True), "cantabile": (3, True),
    "con brio": (6, False), "con fuoco": (7, False), "con moto": (4, False),
    "appassionato": (6, True), "tranquillo": (-4, True),
    "grazioso": (-2, True), "leggiero": (-3, False), "risoluto": (5, False),
    "pesante": (4, False), "misterioso": (-4, True), "maestoso": (4, False),
    "marcato": (3, False), "scherzando": (2, False), "brillante": (4, False),
    "giocoso": (2, False), "energico": (6, False), "delicato": (-5, True),
    "lamentoso": (-3, True), "nobile": (2, False), "semplice": (-3, True),
    "teneramente": (-4, True), "feroce": (8, False), "furioso": (8, False),
    "amoroso": (-3, True), "pastorale": (-3, True), "lugubre": (-4, False),
    "secco": (-2, False), "rubato": (1, True), "sforzando": (6, False),
}

# 速度变化词(rubato 家族;时值变形在 apply_rit_accel 已有)
TEMPO_CHANGE_WORDS = {
    "ritardando": 0.7, "ritenuto": 0.75, "rallentando": 0.7,
    "allargando": 0.7, "accelerando": 1.3, "stringendo": 1.25,
    "affrettando": 1.25, "calando": 0.85, "smorzando": 0.8,
    "morendo": 0.7, "a tempo": 1.0, "tempo primo": 1.0,
    "slentando": 0.8, "stretto": 1.2,
}


def _find_all(text, lexicon):
    """按词长降序在 text 中找 lexicon 词(避免子串误配)。返回 [(词, 值)]。"""
    text = text.lower()
    found = []
    for word in sorted(lexicon, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text):
            found.append((word, lexicon[word]))
    return found


def interpret_italian(text):
    """解析术语串 → 组合语义。"""
    if not text:
        return None
    tempo_hits = _find_all(text, TEMPO_WORDS)
    mod_hits = _find_all(text, MODIFIERS)
    expr_hits = _find_all(text, EXPRESSION_WORDS)
    if not (tempo_hits or expr_hits or mod_hits):
        return None

    tempo = tempo_hits[0][1] if tempo_hits else None
    t_scale = 1.0
    v_scale = 1.0
    for w, (ts, vs) in mod_hits:
        t_scale *= ts
        v_scale *= vs
    v_delta = sum(d for _, (d, _l) in expr_hits)
    legato = any(l for _, (_d, l) in expr_hits)

    bpm = round(tempo * t_scale) if tempo else None
    return {
        "text": text,
        "matched": [w for w, _ in tempo_hits + mod_hits + expr_hits],
        "base_tempo": tempo,
        "bpm": bpm,
        "tempo_scale": round(t_scale, 3),
        "velocity_delta": round(v_delta * v_scale, 1),
        "legato": legato,
        "expressions": [w for w, _ in expr_hits],
    }
