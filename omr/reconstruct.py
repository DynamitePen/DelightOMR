"""omr.reconstruct — 亚像素谱线 + 制谱几何 MusicXML 重建器(替代 Audiveris)。

输入: 灰度谱面图 gray + 159 类检测框 dets = [{cls, x1, y1, x2, y2, conf}]
输出: music21.stream.Score (可无损导出标准 MusicXML) + 诊断信息 dict。

核心模块:
1. detect_staff_lines_subpixel: 5 线梳状模板 + 质心精修(亚像素 <0.2px 精度);
2. group_systems_and_parts: 谱表聚类成系统 + 大括号识别大谱表分组;
3. segment_measures: 小节线聚类切分小节;
4. parse_clef_key_time: 谱号 / 调号 / 拍号(跨系统继承 + 中途换谱号/拍号支持);
5. decode_pitch: 音符头中心 y 精确阶数 + 谱号 + 调号 + 小节内临时升降号传播 + 8va;
6. decode_measure_events: 符干关联→和弦/声部、符杠/符尾/附点/三连音→精确时值、休止符、小节拍数守恒检查;
7. attach_expressions: 力度字母组(Dynamic)、渐强渐弱(Crescendo/Diminuendo)、演奏法、延音踏板、连线/延音线。
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from music21 import (
    articulations as m21art,
    clef as m21clef,
    dynamics as m21dyn,
    duration as m21dur,
    expressions as m21expr,
    key as m21key,
    layout as m21layout,
    meter as m21meter,
    note as m21note,
    pitch as m21pitch,
    chord as m21chord,
    stream as m21stream,
    tie as m21tie,
)

from omr.dynamics_grouping import _group_letter_dynamics

DIATONIC_LETTERS = ["C", "D", "E", "F", "G", "A", "B"]
SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]

# 每个谱号最底线(step=0)对应的自然音级索引 (octave * 7 + letter_idx)
CLEF_BOTTOM_DIATONIC = {
    "clefG": 4 * 7 + 2,  # E4
    "clefF": 2 * 7 + 4,  # G2
    "clefC": 3 * 7 + 3,  # F3 (C4 在第 3 线 step=4)
    "clefCAlto": 3 * 7 + 3,
    "clefCTenor": 3 * 7 + 1,  # D3 (C4 在第 4 线 step=6)
}

REST_DUR = {
    "restDoubleWhole": 8.0,
    "restWhole": None,  # 整小节休止 = measure_beats
    "restHalf": 2.0,
    "restQuarter": 1.0,
    "rest8th": 0.5,
    "rest16th": 0.25,
    "rest32nd": 0.125,
    "rest64th": 0.0625,
    "rest128th": 0.03125,
}

FLAG_DUR = {
    "flag8th": 0.5,
    "flag16th": 0.25,
    "flag32nd": 0.125,
    "flag64th": 0.0625,
    "flag128th": 0.03125,
}

ACCID_ALTER = {
    "accidentalSharp": 1.0,
    "accidentalSharpSmall": 1.0,
    "accidentalFlat": -1.0,
    "accidentalFlatSmall": -1.0,
    "accidentalNatural": 0.0,
    "accidentalNaturalSmall": 0.0,
    "accidentalDoubleSharp": 2.0,
    "accidentalDoubleFlat": -2.0,
}


def _norm_det(d: dict) -> dict:
    if "cx" in d and "cy" in d:
        return d
    x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
    return {**d, "cx": 0.5 * (x1 + x2), "cy": 0.5 * (y1 + y2),
            "w": max(1.0, x2 - x1), "h": max(1.0, y2 - y1)}


def _safe_ql(val: float):
    """严格量化到 MusicXML 原生可表达的精确 Fraction 时值，彻底杜绝 complex/inexpressible 崩溃。"""
    if val <= 0:
        return Fraction(1, 4)
    allowed = (
        Fraction(1, 16), Fraction(1, 12), Fraction(1, 8), Fraction(1, 6),
        Fraction(3, 16), Fraction(1, 4), Fraction(1, 3), Fraction(3, 8),
        Fraction(1, 2), Fraction(5, 8), Fraction(2, 3), Fraction(3, 4),
        Fraction(7, 8), Fraction(1, 1), Fraction(5, 4), Fraction(4, 3),
        Fraction(3, 2), Fraction(7, 4), Fraction(2, 1), Fraction(5, 2),
        Fraction(3, 1), Fraction(7, 2), Fraction(4, 1), Fraction(6, 1),
        Fraction(8, 1),
    )
    return min(allowed, key=lambda fr: abs(val - float(fr)))


# ---------------------------------------------------------------------------
# 1. 亚像素 5 线谱定位
# ---------------------------------------------------------------------------


def detect_staff_lines_subpixel(gray: np.ndarray, staff_box: dict) -> dict:
    """在检测到的 staff 框内用 5 线梳状模板 + 质心精修求亚像素 5 线 y 坐标。"""
    H, W = gray.shape
    x1 = max(0, int(round(staff_box["x1"])))
    x2 = min(W, int(round(staff_box["x2"])))
    y1 = max(0, int(round(staff_box["y1"])))
    y2 = min(H, int(round(staff_box["y2"])))
    h_box = max(8.0, float(y2 - y1))

    pad = 14
    cy1 = max(0, y1 - pad)
    cy2 = min(H, y2 + pad)
    crop = gray[cy1:cy2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 20:
        d = h_box / 4.0
        y_top = float(y1)
        return {"x1": float(x1), "x2": float(x2), "y_top": y_top,
                "y_bottom": y_top + 4 * d, "d_staff": d,
                "lines": [y_top + k * d for k in range(5)]}

    prof = (crop < 170).mean(axis=1).astype(np.float64)
    n = len(prof)
    ys = np.arange(n, dtype=np.float64)

    # 粗搜 5 线梳状得分
    d_min = max(4.0, h_box * 0.19)
    d_max = max(d_min + 1.0, h_box * 0.30)
    best_score = -1.0
    best_y0 = float(y1 - cy1)
    best_d = h_box / 4.0

    y0_lo = max(0.0, (y1 - cy1) - 8.0)
    y0_hi = min(float(n - 1), (y1 - cy1) + 8.0)
    for d in np.arange(d_min, d_max, 0.25):
        for y0 in np.arange(y0_lo, y0_hi, 0.5):
            if y0 + 4.0 * d >= n - 0.5:
                continue
            pts = y0 + np.arange(5) * d
            score = float(np.interp(pts, ys, prof).sum())
            if score > best_score:
                best_score = score
                best_y0 = float(y0)
                best_d = float(d)

    # 逐线质心精修 (±2.5px) + 线性回归拟合
    refined = []
    for k in range(5):
        yk = best_y0 + k * best_d
        lo = max(0, int(math.floor(yk - 2.5)))
        hi = min(n, int(math.ceil(yk + 2.5)) + 1)
        seg = prof[lo:hi]
        s = seg.sum()
        if s > 0.2:
            com = float((np.arange(lo, hi) * seg).sum() / s)
            refined.append(com)
        else:
            refined.append(yk)

    ks = np.arange(5, dtype=np.float64)
    d_fit, y0_fit = np.polyfit(ks, np.array(refined), 1)
    if not (d_min * 0.8 <= d_fit <= d_max * 1.2):
        d_fit, y0_fit = best_d, best_y0
    y_top = float(cy1 + y0_fit)
    d_staff = float(d_fit)
    return {
        "x1": float(x1), "x2": float(x2),
        "y_top": y_top, "y_bottom": y_top + 4.0 * d_staff,
        "d_staff": d_staff,
        "lines": [y_top + k * d_staff for k in range(5)],
    }


# ---------------------------------------------------------------------------
# 2. 系统聚类与大谱表分组
# ---------------------------------------------------------------------------


def _binarize_dark(gray: np.ndarray) -> np.ndarray:
    """自适应墨迹掩码(兼容干净 PDF 与灰度扫描件)。"""
    thr = min(185, max(120, int(np.percentile(gray, 90)) - 45))
    return gray < thr


def detect_barlines_geom(
    gray: np.ndarray,
    sys_st: list[dict],
    noteheads: list[dict],
    header_syms: list[dict],
    dark: np.ndarray | None = None,
) -> list[dict]:
    """用垂直墨迹投影精确检测系统小节线(亚像素几何兜底，解决 YOLO 漏检细长竖线)。"""
    if not sys_st or gray is None or gray.size == 0:
        return []
    if dark is None:
        dark = _binarize_dark(gray)
    H, W = dark.shape
    sys_x1 = min(s["x1"] for s in sys_st)
    sys_x2 = max(s["x2"] for s in sys_st)
    sys_y1 = min(s["y_top"] for s in sys_st)
    sys_y2 = max(s["y_bottom"] for s in sys_st)
    d = float(np.median([s["d_staff"] for s in sys_st]))

    st_sorted = sorted(sys_st, key=lambda s: s["y_top"])
    covs = []
    for st in st_sorted:
        y1 = max(0, int(round(st["y_top"])) + 1)
        y2 = min(H, int(round(st["y_bottom"])) - 1)
        if y2 <= y1 + 4:
            return []
        covs.append(dark[y1:y2, :].mean(axis=0))

    gaps = []
    for i in range(len(st_sorted) - 1):
        gy1 = max(0, int(round(st_sorted[i]["y_bottom"])) + 2)
        gy2 = min(H, int(round(st_sorted[i + 1]["y_top"])) - 2)
        if gy2 > gy1 + 4:
            gaps.append(dark[gy1:gy2, :].mean(axis=0))

    x_lo = max(0, int(round(sys_x1 + 2.2 * d)))
    x_hi = min(W - 1, int(round(sys_x2 - 1.5 * d)))
    if x_hi <= x_lo:
        return []

    hdr_limit = sys_x1 + 8.0 * d
    hdr_ranges = [(h["x1"] - 2.0, h["x2"] + 2.0) for h in header_syms if h["cx"] < hdr_limit]
    # 排斥任何穿过音符头的竖线(彻底消除跨谱表和弦符干被误判为小节线!)
    nh_ranges = [
        (nh["x1"] - 2.0, nh["x2"] + 2.0)
        for nh in noteheads
        if nh["y1"] <= sys_y2 + 0.5 * d and nh["y2"] >= sys_y1 - 0.5 * d
    ]

    accepted = []
    n_st = len(st_sorted)
    if n_st >= 2:
        need_hit = max(2, int(math.ceil(0.6 * n_st)))
        for x in range(x_lo, x_hi + 1):
            if x < hdr_limit and any(a <= x <= b for a, b in hdr_ranges):
                continue
            if any(a <= x <= b for a, b in nh_ranges):
                continue
            xl, xr = max(0, x - 1), min(W, x + 2)
            n_hit = sum(1 for cov in covs if float(cov[xl:xr].max()) >= 0.86)
            if n_st == 2:
                # 钢琴大谱表小节线必贯通两谱表及其中间空隙
                gaps_ok = (not gaps) or all(float(g[xl:xr].max()) >= 0.85 for g in gaps)
                if n_hit == 2 and gaps_ok:
                    accepted.append(x)
            else:
                if n_hit == n_st:
                    accepted.append(x)
                elif n_hit >= need_hit and gaps and any(float(g[xl:xr].max()) >= 0.82 for g in gaps):
                    accepted.append(x)
    else:
        y1 = max(0, int(round(st_sorted[0]["y_top"])) + 1)
        y2 = min(H, int(round(st_sorted[0]["y_bottom"])) - 1)
        ay1, ay2 = max(0, y1 - 6), max(1, y1 - 2)
        by1, by2 = min(H - 1, y2 + 2), min(H, y2 + 6)
        nh_near = [nh for nh in noteheads if nh["y1"] <= y2 + 0.5 * d and nh["y2"] >= y1 - 0.5 * d]
        for x in range(x_lo, x_hi + 1):
            if x < hdr_limit and any(a <= x <= b for a, b in hdr_ranges):
                continue
            if float(covs[0][x]) < 0.90:
                continue
            xl, xr = max(0, x - 1), min(W, x + 2)
            above_clean = float(dark[ay1:ay2, xl:xr].mean()) < 0.30 if ay2 > ay1 else True
            below_clean = float(dark[by1:by2, xl:xr].mean()) < 0.30 if by2 > by1 else True
            if not (above_clean and below_clean):
                continue
            if any(abs(nh["cx"] - x) <= 0.65 * d for nh in nh_near):
                continue
            accepted.append(x)

    if not accepted:
        return []
    runs = []
    rx1 = rx2 = accepted[0]
    for x in accepted[1:]:
        if x == rx2 + 1:
            rx2 = x
        else:
            runs.append((rx1, rx2))
            rx1 = rx2 = x
    runs.append((rx1, rx2))

    max_w = max(10, int(0.55 * d))
    out = []
    for a, b in runs:
        rw = b - a + 1
        if 1 <= rw <= max_w:
            out.append({
                "cls": "barline",
                "x1": float(a), "y1": float(sys_y1),
                "x2": float(b + 1), "y2": float(sys_y2),
                "cx": 0.5 * (a + b + 1), "cy": 0.5 * (sys_y1 + sys_y2),
                "w": float(rw), "h": float(sys_y2 - sys_y1),
                "conf": 1.0,
            })
    return out


def group_systems_and_parts(
    staves: list[dict],
    braces: list[dict],
    barlines: list[dict] | None = None,
    gray: np.ndarray | None = None,
    dark: np.ndarray | None = None,
):
    """按制谱连接性(barline/brace/左边界竖线垂直桥接)把谱表聚合成系统,无连接证据时才回退间距阈值。

    这样既不会把间距 180px 的两个独立钢琴系统粘成 4 谱表(Goldberg/Mikrokosmos),
    也不会把间距 280px 的同一三谱表大系统撕裂成 3 个假系统(Bartok Night's Music)。
    """
    if not staves:
        return [], []
    if dark is None and gray is not None and gray.size > 0:
        dark = _binarize_dark(gray)
    med_h = float(np.median([s["y_bottom"] - s["y_top"] for s in staves]))
    st_sorted = sorted(staves, key=lambda s: s["y_top"])
    connectors = [
        c for c in (list(braces or []) + list(barlines or []))
        if float(c.get("conf", 1.0)) >= 0.45
        and (c.get("cls") != "barline" or (float(c["x2"]) - float(c["x1"])) <= 1.2 * med_h)
    ]

    systems = [[st_sorted[0]]]
    for s in st_sorted[1:]:
        prev = systems[-1][-1]
        gap_top = prev["y_bottom"]
        gap_bot = s["y_top"]
        # 是否存在任一高置信 barline/brace 同时覆盖相邻两谱表之间的空隙
        bridged = any(
            c["y1"] <= gap_top + 12.0 and c["y2"] >= gap_bot - 12.0
            for c in connectors
        )
        # 几何兜底: 仅检查系统最左端贯通相邻谱表空隙的连续竖直系统线(移除易误并紧间距四重奏的右端兜底!)
        if not bridged and dark is not None and (gap_bot - gap_top) <= 2.6 * med_h:
            H_d, W_d = dark.shape
            gy1 = max(0, int(round(gap_top)) + 2)
            gy2 = min(H_d, int(round(gap_bot)) - 2)
            if gy2 > gy1 + 4:
                min_x1 = min(prev["x1"], s["x1"])
                xl = max(0, int(round(min_x1)) - 10)
                xr = min(W_d, int(round(min_x1)) + 14)
                if xr > xl and float(dark[gy1:gy2, xl:xr].mean(axis=0).max()) >= 0.90:
                    bridged = True
        if bridged or (not connectors and dark is None and (gap_bot - gap_top) <= 1.7 * med_h):
            systems[-1].append(s)
        else:
            systems.append([s])

    sys_braced_pairs = []
    for sys_st in systems:
        pairs = set()
        for br in braces:
            cov = [i for i, st in enumerate(sys_st)
                   if br["y1"] - 15 <= st["y_top"] <= br["y2"] + 15
                   or br["y1"] - 15 <= st["y_bottom"] <= br["y2"] + 15]
            if len(cov) >= 2:
                for a in range(len(cov) - 1):
                    pairs.add((cov[a], cov[a + 1]))
        sys_braced_pairs.append(pairs)
    return systems, sys_braced_pairs


# ---------------------------------------------------------------------------
# 3. 小节切分
# ---------------------------------------------------------------------------


def segment_measures(sys_staves: list[dict], barlines: list[dict]) -> list[tuple[float, float]]:
    sys_x1 = min(s["x1"] for s in sys_staves)
    sys_x2 = max(s["x2"] for s in sys_staves)
    sys_y1 = min(s["y_top"] for s in sys_staves)
    sys_y2 = max(s["y_bottom"] for s in sys_staves)
    d = float(np.median([s["d_staff"] for s in sys_staves]))

    cand_xs = []
    for b in barlines:
        if b["y2"] < sys_y1 - 1.5 * d or b["y1"] > sys_y2 + 1.5 * d:
            continue
        # 过滤短竖线(只跨一小段而非整谱表高)
        if b["h"] < 2.8 * d:
            continue
        cand_xs.append(b["cx"])
    cand_xs.sort()

    # 合并靠近的复纵线/双小节线
    merged = []
    for x in cand_xs:
        if merged and x - merged[-1] <= 1.2 * d:
            merged[-1] = 0.5 * (merged[-1] + x)
        else:
            merged.append(x)

    # 移除系统最左端起始小节线
    inner = [x for x in merged if sys_x1 + 1.8 * d < x < sys_x2 - 1.5 * d]
    edges = [sys_x1] + inner + [sys_x2]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] - edges[i] > 1.5 * d]


# ---------------------------------------------------------------------------
# 4. 谱号 / 调号 / 拍号
# ---------------------------------------------------------------------------


def _parse_timesig_digits(ts_dets: list[dict], staff: dict) -> tuple[int, int] | None:
    if not ts_dets:
        return None
    d = staff["d_staff"]
    mid_y = 0.5 * (staff["y_top"] + staff["y_bottom"])
    for t in ts_dets:
        if t["cls"] == "timeSigCommon":
            return (4, 4)
        if t["cls"] == "timeSigCutCommon":
            return (2, 2)
    digits = [t for t in ts_dets if t["cls"].startswith("timeSig") and t["cls"][-1].isdigit()]
    if not digits:
        return None
    # 按 x 分成靠近的一组拍号(取最靠左的一组)
    digits.sort(key=lambda t: t["cx"])
    first_x = digits[0]["cx"]
    grp = [t for t in digits if abs(t["cx"] - first_x) <= 2.2 * d]
    top = sorted([t for t in grp if t["cy"] < mid_y], key=lambda t: t["cx"])
    bot = sorted([t for t in grp if t["cy"] >= mid_y], key=lambda t: t["cx"])
    if not top or not bot:
        return None
    try:
        num = int("".join(t["cls"][-1] for t in top))
        den = int("".join(t["cls"][-1] for t in bot))
        if 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32):
            return (num, den)
    except ValueError:
        pass
    return None


def _key_alter_map(key_sharps: int) -> dict[str, float]:
    amap = {l: 0.0 for l in DIATONIC_LETTERS}
    if key_sharps > 0:
        for l in SHARP_ORDER[: min(key_sharps, 7)]:
            amap[l] = 1.0
    elif key_sharps < 0:
        for l in FLAT_ORDER[: min(-key_sharps, 7)]:
            amap[l] = -1.0
    return amap


def _clef_bottom_diatonic(clef_info) -> int:
    """支持静态谱号名 str 或带精确 y 位置的 (cls, c4_step) 元组。
    对任意位置的 C 谱号(高音/次中音/中音/女中音/男中音)，直接按谱号中心 y 反推中央 C(C4) 阶数！
    """
    if isinstance(clef_info, tuple):
        cname, c4_step = clef_info
        if cname == "clefC" and c4_step is not None:
            return (4 * 7 + 0) - int(c4_step)
        clef_info = cname
    return CLEF_BOTTOM_DIATONIC.get(clef_info, CLEF_BOTTOM_DIATONIC["clefG"])


def decode_pitch(
    nh_cy: float,
    staff: dict,
    clef_info,
    key_sharps: int,
    measure_accids: dict[tuple[str, int], float],
    explicit_alter: float | None = None,
    ottava_semis: int = 0,
) -> m21pitch.Pitch:
    d = staff["d_staff"]
    step = int(round((staff["y_bottom"] - nh_cy) / (0.5 * d)))
    base = _clef_bottom_diatonic(clef_info)
    dia = base + step
    octave = dia // 7
    letter = DIATONIC_LETTERS[dia % 7]

    if explicit_alter is not None:
        alter = explicit_alter
        measure_accids[(letter, octave)] = alter
    elif (letter, octave) in measure_accids:
        alter = measure_accids[(letter, octave)]
    else:
        alter = _key_alter_map(key_sharps)[letter]

    p = m21pitch.Pitch(f"{letter}{octave}")
    if alter != 0.0:
        p.accidental = m21pitch.Accidental(alter)
    if ottava_semis:
        p.midi += ottava_semis
    return p


# ---------------------------------------------------------------------------
# 5. 小节事件解码(音符头 + 符干 + 符杠/符尾 + 附点 + 三连音 + 休止 + 声部)
# ---------------------------------------------------------------------------


def _attach_noteheads_to_chords(nh_list: list[dict], stems: list[dict], d: float):
    """按共享符干(或无符干时按 x 对齐)把音符头聚成和弦事件。"""
    stem_groups: dict[int, list[dict]] = defaultdict(list)
    stem_dirs: dict[int, str] = {}
    stemless: list[dict] = []

    for h in nh_list:
        best_i = None
        best_score = 1e9
        for si, s in enumerate(stems):
            # 符干 x 必须紧贴音符头左右边缘或中心
            dx = min(abs(s["cx"] - h["x1"]), abs(s["cx"] - h["x2"]), abs(s["cx"] - h["cx"]))
            if dx > 0.95 * d:
                continue
            # 符干 y 范围必须覆盖音符头附近
            if h["cy"] < s["y1"] - 1.3 * d or h["cy"] > s["y2"] + 1.3 * d:
                continue
            sc = dx + 0.1 * max(0.0, s["y1"] - h["cy"], h["cy"] - s["y2"])
            if sc < best_score:
                best_score = sc
                best_i = si
        if best_i is not None:
            stem_groups[best_i].append(h)
        else:
            stemless.append(h)

    events = []
    for si, hs in stem_groups.items():
        s = stems[si]
        mean_y = sum(h["cy"] for h in hs) / len(hs)
        mid_s = 0.5 * (s["y1"] + s["y2"])
        direction = "up" if mid_s < mean_y else "down"
        events.append({
            "kind": "chord",
            "x": sum(h["cx"] for h in hs) / len(hs),
            "noteheads": sorted(hs, key=lambda z: -z["cy"]),
            "stem": s,
            "stem_dir": direction,
        })

    # 无符干音符(全音符/二分无干或漏检符干)按 x 聚类
    stemless.sort(key=lambda h: h["cx"])
    cur = []
    for h in stemless:
        if cur and abs(h["cx"] - cur[-1]["cx"]) <= 0.65 * d:
            cur.append(h)
        else:
            if cur:
                events.append({
                    "kind": "chord",
                    "x": sum(z["cx"] for z in cur) / len(cur),
                    "noteheads": sorted(cur, key=lambda z: -z["cy"]),
                    "stem": None,
                    "stem_dir": "none",
                })
            cur = [h]
    if cur:
        events.append({
            "kind": "chord",
            "x": sum(z["cx"] for z in cur) / len(cur),
            "noteheads": sorted(cur, key=lambda z: -z["cy"]),
            "stem": None,
            "stem_dir": "none",
        })
    return events


def _count_beams_on_stem(stem: dict, beams: list[dict], stem_dir: str, d: float) -> int:
    sx = stem["cx"]
    sy1, sy2 = stem["y1"], stem["y2"]
    mid_s = 0.5 * (sy1 + sy2)
    # 只统计落在符干外半侧(靠近符干尖端)的符杠，避免同谱表异声部符杠串扰
    # 使用垂直区间重叠而非 b["cy"]，兼容大斜率符杠!
    if stem_dir == "up":
        tip_lo, tip_hi = sy1 - 1.0 * d, mid_s + 0.4 * d
        tip_y = sy1
    elif stem_dir == "down":
        tip_lo, tip_hi = mid_s - 0.4 * d, sy2 + 1.0 * d
        tip_y = sy2
    else:
        tip_lo, tip_hi = sy1 - 1.0 * d, sy2 + 1.0 * d
        tip_y = mid_s
    hits: list[dict] = []
    for b in beams:
        if b["x1"] - 0.55 * d <= sx <= b["x2"] + 0.55 * d:
            if b["y2"] >= tip_lo and b["y1"] <= tip_hi:
                hits.append(b)
    if not hits:
        return 0
    # 仅去重"同一层水平相邻接续段"(水平重叠很小 < 0.30*min_w 且 cy 接近 <= 0.48*d);
    # 绝不合并大幅水平重叠的平行多层符杠(如 16 分/32 分斜杠!)，避免时值膨胀 2x-4x!
    hits.sort(key=lambda b: (b["cy"], b["x1"]))
    uniq: list[dict] = []
    for b in hits:
        merged = False
        bw = max(1.0, b["x2"] - b["x1"])
        for u in uniq:
            uw = max(1.0, u["x2"] - u["x1"])
            h_ov = max(0.0, min(b["x2"], u["x2"]) - max(b["x1"], u["x1"]))
            if h_ov < 0.30 * min(bw, uw) and abs(b["cy"] - u["cy"]) <= 0.48 * d:
                merged = True
                break
        if not merged:
            uniq.append(b)
    return min(4, len(uniq))


def _flag_dur_on_stem(stem: dict, flags: list[dict], stem_dir: str, d: float) -> float | None:
    tip_y = stem["y1"] if stem_dir == "up" else stem["y2"]
    best_d = 1e9
    best_dur = None
    for f in flags:
        dx = abs(f["cx"] - stem["cx"])
        dy = min(abs(f["y1"] - tip_y), abs(f["y2"] - tip_y), abs(f["cy"] - tip_y))
        if dx <= 2.2 * d and dy <= 2.5 * d:
            dist = dx + dy
            if dist < best_d:
                best_d = dist
                for pref, dur in FLAG_DUR.items():
                    if f["cls"].startswith(pref):
                        best_dur = dur
                        break
    return best_dur


def _count_dots_for_event(ev_x2: float, nh_ys: list[float], dots: list[dict], d: float) -> int:
    matched = []
    for dt in dots:
        if not (0.15 * d <= dt["cx"] - ev_x2 <= 2.2 * d):
            continue
        if any(abs(dt["cy"] - ny) <= 0.65 * d for ny in nh_ys):
            matched.append(dt["cx"])
    if not matched:
        return 0
    matched.sort()
    # 按 x 聚类去重同一列多和弦音的附点 (只算 1 个或 2 个附点列)
    cols = [matched[0]]
    for x in matched[1:]:
        if x - cols[-1] > 0.45 * d:
            cols.append(x)
    return min(2, len(cols))


def _tuplet_ratio_at(x: float, tuplets_b: list[dict], tuplet_nums: list[dict], d: float) -> tuple[int, int] | None:
    for tb in tuplets_b:
        if tb["x1"] - 0.5 * d <= x <= tb["x2"] + 0.5 * d:
            # 找括号中心附近的数字
            for tn in tuplet_nums:
                if tb["x1"] - d <= tn["cx"] <= tb["x2"] + d and tn["cls"][-1].isdigit():
                    n = int(tn["cls"][-1])
                    if n == 3:
                        return (3, 2)
                    if n == 5:
                        return (5, 4)
                    if n == 6:
                        return (6, 4)
                    if n == 7:
                        return (7, 4)
                    if n == 2:
                        return (2, 3)
            return (3, 2)
    return None


def _find_accidental_for_nh(nh: dict, accids: list[dict], used_accids: set[int], d: float) -> float | None:
    """在音符头左侧寻找同行/同间升降号(兼容密集和弦水平堆叠变音记号)。"""
    best_i = None
    best_score = 1e9
    for i, a in enumerate(accids):
        if i in used_accids:
            continue
        dx = nh["cx"] - a["cx"]
        dy = abs(nh["cy"] - a["cy"])
        # 允许密集和弦左侧堆叠变音记号最远 6.0*d，但严格要求同一线/间(|dy| <= 0.48*d 优先)
        if 0.15 * d <= dx <= 6.2 * d and dy <= 0.62 * d:
            # 优先匹配垂直高度最接近(同行/同间)，其次水平最近
            sc = dy * 8.0 + dx
            if sc < best_score:
                best_score = sc
                best_i = i
    if best_i is not None:
        used_accids.add(best_i)
        return ACCID_ALTER.get(accids[best_i]["cls"])
    return None


def _separate_voices(events: list[dict], measure_beats: float, d: float,
                     staff_mid_y: float | None = None) -> list[list[dict]]:
    """根据符干方向与横向重叠分离多声部。
    拆成双声部时，按休止符 cy 相对谱表中线位置将休止符准确分配到上/下声部。
    """
    if not events:
        return [[]]
    evs = sorted(events, key=lambda e: e["x"])
    ups = [e for e in evs if e["stem_dir"] == "up"]
    downs = [e for e in evs if e["stem_dir"] == "down"]
    has_opp_overlap = any(abs(u["x"] - dw["x"]) <= 1.2 * d for u in ups for dw in downs)
    if has_opp_overlap and ups and downs:
        v1, v2 = [], []
        for e in evs:
            if e["stem_dir"] == "up":
                v1.append(e)
            elif e["stem_dir"] == "down":
                v2.append(e)
            elif e["kind"] == "rest" and staff_mid_y is not None and "cy" in e:
                (v1 if e["cy"] <= staff_mid_y else v2).append(e)
            else:
                v1.append(e)
        return [v1, v2] if v1 and v2 else [evs]

    voices: list[list[dict]] = []
    for e in evs:
        placed = False
        for v in voices:
            if abs(e["x"] - v[-1]["x"]) > 0.55 * d:
                v.append(e)
                placed = True
                break
        if not placed:
            voices.append([e])
    return voices


def _align_measure_voices_by_x(voices_by_staff: list[list[list[dict]]], d: float, meas_beats: float):
    """跨谱表 + 跨声部 x 坐标拍位同步(ECV 垂直对齐公理: 同一 x 列必须同拍发声!)。

    返回每个 (staff_idx, voice_idx, event_idx) 的精确 beat offset (Fraction)。
    """
    all_evs = []
    for si, voices in enumerate(voices_by_staff):
        for vi, vevs in enumerate(voices):
            for ei, ev in enumerate(vevs):
                all_evs.append((ev["x"], si, vi, ei, _safe_ql(ev["dur"])))
    if not all_evs:
        return {}

    all_evs.sort(key=lambda t: t[0])
    # 按 x 聚类为垂直同步列(tolerance = 0.65 * d)
    cols: list[list[tuple]] = [[all_evs[0]]]
    for item in all_evs[1:]:
        if item[0] - cols[-1][0][0] <= 0.65 * d:
            cols[-1].append(item)
        else:
            cols.append([item])

    # 按声部推进每列拍位: 新列的起始拍 = 前续列中仍在结束于该列前/恰在此时结束的最大合法进度
    # 简洁稳健版: 维护每个 (si, vi) 的当前推进拍位 cursor[(si, vi)],
    # 同一列的起始拍取该列内各 (si, vi) cursor 的最大值(避免多声部互相错位!)。
    cursor: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
    offsets: dict[tuple[int, int, int], Fraction] = {}
    for col in cols:
        # 仅在各声部进度非常接近(差 <= 0.5 拍)时才对齐,避免单个漏检符杠把整小节撑成 2 倍长!
        col_cursors = [cursor[(si, vi)] for _x, si, vi, _ei, _dur in col]
        c_min, c_max = min(col_cursors), max(col_cursors)
        shared_off = c_max if (c_max - c_min) <= Fraction(1, 2) else None
        for _x, si, vi, ei, dur in col:
            off = shared_off if shared_off is not None else cursor[(si, vi)]
            offsets[(si, vi, ei)] = off
            cursor[(si, vi)] = off + dur
    return offsets


def _make_m21_element(ev: dict, is_grace: bool = False):
    ql = 0.0 if is_grace else _safe_ql(ev["dur"])
    if ev["kind"] == "rest":
        r = m21note.Rest()
        r.duration = m21dur.Duration(ql)
        return r
    pitches = ev["pitches"]
    if len(pitches) == 1:
        obj = m21note.Note(pitches[0])
    else:
        obj = m21chord.Chord(pitches)
    if is_grace:
        obj = obj.getGrace()
    else:
        obj.duration = m21dur.Duration(ql)
    if ev.get("tie_start"):
        obj.tie = m21tie.Tie("start")
    return obj


def _parse_key_signature_valid(ks_cands: list[dict], st: dict) -> int:
    """硬乐理五度圈调号校验器：禁止升降混排、过滤置信噪声、横向去重、限定合法谱表垂直带及 [-7, +7]。"""
    if not ks_cands:
        return 0
    d = max(4.0, float(st["d_staff"]))
    y_lo = float(st["y_top"]) - 1.2 * d
    y_hi = float(st["y_bottom"]) + 1.2 * d
    valid = [
        x for x in ks_cands
        if x.get("cls") in ("keySharp", "keyFlat")
        and float(x.get("conf", 1.0)) >= 0.30
        and y_lo <= float(x["cy"]) <= y_hi
    ]
    if not valid:
        return 0
    sharps = [x for x in valid if x["cls"] == "keySharp"]
    flats = [x for x in valid if x["cls"] == "keyFlat"]
    # 五度圈硬约束：绝不允许同一调号内升降号混排，按主类+置信度和胜出
    if len(sharps) > len(flats):
        chosen = sharps
        sign = 1
    elif len(flats) > len(sharps):
        chosen = flats
        sign = -1
    else:
        s_conf = sum(float(x.get("conf", 1.0)) for x in sharps)
        f_conf = sum(float(x.get("conf", 1.0)) for x in flats)
        chosen = sharps if s_conf >= f_conf else flats
        sign = 1 if s_conf >= f_conf else -1
    # 按 x 排序并去重重叠重复框 (距离 < 0.4 * d_staff)
    chosen.sort(key=lambda x: float(x["cx"]))
    dedup = []
    for x in chosen:
        if not dedup or float(x["cx"]) - float(dedup[-1]["cx"]) >= 0.4 * d:
            dedup.append(x)
    count = min(7, len(dedup))
    return sign * count


def _optimize_voice_rhythm_dp(vevs: list[dict], meas_beats: float, max_cost: float = 2.2) -> list[dict]:
    """保守动态规划节拍守恒优化器（仅在单声部轻微差拍时修正最多 1 个可疑附点/符杠/符尾）。"""
    if len(vevs) < 2 or meas_beats <= 0:
        return vevs
    raw_sum = sum(float(e.get("dur", 0.0)) for e in vevs)
    if abs(raw_sum - meas_beats) <= 0.05:
        return vevs
    if not (0.5 * meas_beats <= raw_sum <= 1.6 * meas_beats):
        return vevs
    target = int(round(meas_beats * 8.0))
    if target <= 0 or target > 128:
        return vevs

    cand_lists: list[list[tuple[int, float]]] = []
    for ev in vevs:
        u0 = max(1, int(round(float(ev.get("dur", 0.25)) * 8.0)))
        cands: dict[int, float] = {u0: 0.0}
        kind = ev.get("kind")
        if kind == "chord":
            hs = ev.get("noteheads") or []
            fcls = hs[0]["cls"] if hs else ""
            if "Half" not in fcls and "Whole" not in fcls and "DoubleWhole" not in fcls:
                if u0 % 2 == 0:
                    cands.setdefault(int(u0 * 3 // 2), 1.2)
                if u0 % 3 == 0 and u0 // 3 >= 1:
                    cands.setdefault(int((u0 * 2) // 3), 1.2)
                cands.setdefault(u0 * 2, 1.8)
                if u0 >= 2 and u0 % 2 == 0:
                    cands.setdefault(u0 // 2, 1.8)
        elif kind == "rest" and not ev.get("is_whole_rest"):
            if u0 % 2 == 0:
                cands.setdefault(int(u0 * 3 // 2), 1.2)
            if u0 % 3 == 0 and u0 // 3 >= 1:
                cands.setdefault(int((u0 * 2) // 3), 1.2)
            cands.setdefault(u0 * 2, 1.6)
            if u0 >= 2 and u0 % 2 == 0:
                cands.setdefault(u0 // 2, 1.6)
        cand_lists.append([(u, c) for u, c in cands.items() if 1 <= u <= target])

    layers: list[dict[int, tuple[float, int, int]]] = [{0: (0.0, -1, 0)}]
    for cl in cand_lists:
        cur: dict[int, tuple[float, int, int]] = {}
        for s_prev, (cost_prev, _, _) in layers[-1].items():
            if cost_prev > max_cost:
                continue
            for u, cu in cl:
                ns = s_prev + u
                if ns > target:
                    continue
                nc = cost_prev + cu
                if nc > max_cost:
                    continue
                old = cur.get(ns)
                if old is None or nc < old[0]:
                    cur[ns] = (nc, s_prev, u)
        if not cur:
            return vevs
        layers.append(cur)

    end = layers[-1].get(target)
    if end is None or end[0] <= 0.0 or end[0] > max_cost:
        return vevs

    chosen_u = [0] * len(vevs)
    s = target
    for i in range(len(vevs), 0, -1):
        _c, sp, u = layers[i][s]
        chosen_u[i - 1] = u
        s = sp

    return [{**ev, "dur": chosen_u[i] / 8.0} for i, ev in enumerate(vevs)]


# ---------------------------------------------------------------------------
# 6. 主重建函数
# ---------------------------------------------------------------------------


def reconstruct_score(
    gray: np.ndarray,
    dets: list[dict],
    default_time_sig: tuple[int, int] = (4, 4),
    _force_explicit_ts: bool = False,
    initial_state: dict | None = None,
    vector_hints: dict | None = None,
) -> tuple[m21stream.Score, dict]:
    """从灰度图 + 159 类检测框重建完整 MusicXML (music21 Score)。"""
    norm_dets = [_norm_det(d) for d in dets]
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for d in norm_dets:
        by_cls[d["cls"]].append(d)

    vec_staves = list(vector_hints.get("staves", [])) if (vector_hints and vector_hints.get("is_vector")) else []
    vec_barlines = list(vector_hints.get("barlines", [])) if (vector_hints and vector_hints.get("is_vector")) else []

    staff_raw = by_cls.get("staff", [])
    if not staff_raw and not vec_staves:
        # 兜底: 空乐谱
        sc = m21stream.Score()
        sc.append(m21stream.Part())
        return sc, {
            "systems": 0, "measures": 0, "notes": 0, "dynamics": 0, "hairpins": 0,
            "final_state": initial_state or {"part_state": [], "has_explicit_ts": False},
        }

    dark = _binarize_dark(gray) if gray is not None and gray.size > 0 else None
    staves = [detect_staff_lines_subpixel(gray, sb) for sb in staff_raw]

    # 矢量 PDF 双通道融合: 用 0.00px 精确矢量谱线替换 YOLO 框，并补入 YOLO 漏检的谱表
    if vec_staves:
        matched_vec: set[int] = set()
        for i, st in enumerate(staves):
            s_mid = 0.5 * (st["y_top"] + st["y_bottom"])
            sd = max(4.0, st["d_staff"])
            best_j, best_dist = None, 1e9
            for j, vs in enumerate(vec_staves):
                v_mid = 0.5 * (vs["y_top"] + vs["y_bottom"])
                dist = abs(s_mid - v_mid)
                if dist <= 1.5 * sd and dist < best_dist:
                    best_dist, best_j = dist, j
            if best_j is not None:
                staves[i] = dict(vec_staves[best_j])
                matched_vec.add(best_j)
        for j, vs in enumerate(vec_staves):
            if j not in matched_vec:
                staves.append(dict(vs))
        staves.sort(key=lambda s: (s["y_top"], s["x1"]))

    barlines = by_cls.get("barline", []) + vec_barlines
    systems, sys_braced_pairs = group_systems_and_parts(staves, by_cls.get("brace", []), barlines, dark=dark)

    # 确定全局乐谱 Part 数(取最大系统谱表数)
    n_parts = max(len(sys_st) for sys_st in systems)
    parts = []
    for pi in range(n_parts):
        p = m21stream.Part(id=f"P{pi + 1}")
        p.partName = f"Staff {pi + 1}"
        parts.append(p)

    # 跨系统 / 跨页持续状态(每 Part 独立; clef 支持 (cls, c4_step) 精确 C 谱号位置)
    init_ps = initial_state.get("part_state") if initial_state else None
    if init_ps:
        part_state = [
            dict(init_ps[min(pi, len(init_ps) - 1)])
            for pi in range(n_parts)
        ]
        has_explicit_ts = _force_explicit_ts or bool(initial_state.get("has_explicit_ts", False))
    else:
        part_state = [
            {"clef": ("clefG" if pi == 0 else "clefF", None), "key_sharps": 0, "time_sig": default_time_sig}
            for pi in range(n_parts)
        ]
        has_explicit_ts = _force_explicit_ts
    raw_measure_ends: list[float] = []

    def _clef_tuple(c_det: dict, st: dict):
        if c_det["cls"] == "clefC":
            raw_step = (st["y_bottom"] - c_det["cy"]) / (0.5 * st["d_staff"])
            # 对齐到合法 C 谱号谱线: Soprano(0), Alto(4), Tenor(6)
            c4_step = min((0, 4, 6), key=lambda k: abs(raw_step - k))
            return ("clefC", c4_step)
        return (c_det["cls"], None)

    score_meas_idx = 0
    global_beat = Fraction(0, 1)
    total_notes = 0
    total_dyns = 0
    total_hps = 0
    # 收集所有待用符号(除 staff/brace/barline)
    sys_sym_pool = [d for d in norm_dets if d["cls"] not in ("staff", "brace", "barline")]

    # 为每个系统计算上下归属边界(力度记号放宽至相邻系统中点，避免低音加线下方的力度被误裁!)
    sys_bounds_y = []
    for si_b, sst in enumerate(systems):
        sd_b = float(np.median([s["d_staff"] for s in sst]))
        sy1_b = min(s["y_top"] for s in sst)
        sy2_b = max(s["y_bottom"] for s in sst)
        lo_dyn = sy1_b - 6.0 * sd_b
        hi_dyn = sy2_b + 6.0 * sd_b
        if si_b > 0:
            prev_bot = max(s["y_bottom"] for s in systems[si_b - 1])
            lo_dyn = max(lo_dyn, 0.5 * (prev_bot + sy1_b))
        if si_b + 1 < len(systems):
            nxt_top = min(s["y_top"] for s in systems[si_b + 1])
            hi_dyn = min(hi_dyn, 0.5 * (sy2_b + nxt_top))
        sys_bounds_y.append((sy1_b - 3.5 * sd_b, sy2_b + 3.5 * sd_b, lo_dyn, hi_dyn))

    for sys_idx, sys_st in enumerate(systems):
        sys_d = float(np.median([s["d_staff"] for s in sys_st]))
        sys_y1, sys_y2, dyn_y1, dyn_y2 = sys_bounds_y[sys_idx]

        # 过滤属于该系统的符号(力度记号使用放宽后的相邻系统中点边界)
        sys_dets = [
            x for x in sys_sym_pool
            if (dyn_y1 <= x["cy"] <= dyn_y2 if x["cls"].startswith("dynamic") else sys_y1 <= x["cy"] <= sys_y2)
        ]

        # 亚像素几何小节线兜底 + 经墨迹与音符头验证的高置信 YOLO 小节线合并
        sys_nh = [x for x in sys_dets if x["cls"].startswith("notehead")]
        sys_hdr = [x for x in sys_dets if x["cls"].startswith(("clef", "key", "timeSig"))]
        geom_bars = detect_barlines_geom(gray, sys_st, sys_nh, sys_hdr, dark=dark)
        raw_yolo_bars = [
            b for b in barlines
            if b.get("conf", 1.0) >= 0.45 and b["y2"] >= sys_y1 and b["y1"] <= sys_y2
        ]
        if dark is not None and raw_yolo_bars:
            H_d, W_d = dark.shape
            need_st = max(1, int(math.ceil(0.5 * len(sys_st))))
            yolo_bars_sys = []
            for b in raw_yolo_bars:
                bcx = b["cx"]
                if any(nh["x1"] - 1.5 <= bcx <= nh["x2"] + 1.5 for nh in sys_nh):
                    continue
                xl, xr = max(0, int(round(bcx)) - 2), min(W_d, int(round(bcx)) + 3)
                if xr <= xl:
                    continue
                hit_st = 0
                for st in sys_st:
                    sy_a = max(0, int(round(st["y_top"])) + 1)
                    sy_b = min(H_d, int(round(st["y_bottom"])) - 1)
                    if sy_b > sy_a and float(dark[sy_a:sy_b, xl:xr].mean(axis=0).max()) >= 0.65:
                        hit_st += 1
                if hit_st >= need_st:
                    yolo_bars_sys.append(b)
        else:
            yolo_bars_sys = raw_yolo_bars
        measures_x = segment_measures(sys_st, geom_bars + yolo_bars_sys + [
            vb for vb in vec_barlines
            if vb["y2"] >= sys_y1 and vb["y1"] <= sys_y2
            and vb["cx"] > min(s["x1"] for s in sys_st) + 2.2 * sys_d
            and not any(nh["x1"] - 1.5 <= vb["cx"] <= nh["x2"] + 1.5 for nh in sys_nh)
        ])
        if not measures_x:
            continue

        # 按竖直最近谱表分配每个符号(符干/符杠/符尾均保留系统级池以支持跨谱表音符!)
        def _nearest_staff_idx(cy: float) -> int:
            return min(
                range(len(sys_st)),
                key=lambda i: 0.0 if sys_st[i]["y_top"] <= cy <= sys_st[i]["y_bottom"]
                else min(abs(cy - sys_st[i]["y_top"]), abs(cy - sys_st[i]["y_bottom"])),
            )

        staff_dets: list[list[dict]] = [[] for _ in range(len(sys_st))]
        sys_stems: list[dict] = []
        sys_beams: list[dict] = []
        sys_flags: list[dict] = []
        for x in sys_dets:
            if x["cls"] == "stem":
                sys_stems.append(x)
            elif x["cls"] == "beam":
                sys_beams.append(x)
            elif x["cls"].startswith("flag"):
                sys_flags.append(x)
            elif not x["cls"].startswith("dynamic") and x["cls"] not in ("slur", "tie"):
                staff_dets[_nearest_staff_idx(x["cy"])].append(x)

        # 本系统的音符 x -> (x, part_idx, meas_num, beat_off, m21_obj) 映射，供力度/hairpin 吸附
        sys_onset_map: list[tuple[float, int, int, float, object]] = []

        # 预先为系统内每小节创建一个 Measure 容器
        part_measures: list[list[m21stream.Measure]] = [[] for _ in range(n_parts)]
        meas_durations: list[Fraction] = []
        sys_ts = part_state[0]["time_sig"]

        # 若系统左侧第一个小节内有拍号/调号/谱号变化，更新系统状态
        for si, st in enumerate(sys_st):
            ts_cands = [x for x in staff_dets[si] if x["cls"].startswith("timeSig") and x["cx"] < measures_x[0][1]]
            parsed_ts = _parse_timesig_digits(ts_cands, st)
            if parsed_ts:
                has_explicit_ts = True
                part_state[si]["time_sig"] = parsed_ts
                if si == 0:
                    sys_ts = parsed_ts

        for si, st in enumerate(sys_st):
            ks_cands = [x for x in staff_dets[si]
                        if x["cls"] in ("keySharp", "keyFlat") and x["cx"] < measures_x[0][1]]
            if ks_cands:
                part_state[si]["key_sharps"] = _parse_key_signature_valid(ks_cands, st)

        for si, st in enumerate(sys_st):
            cl_lim = min(measures_x[0][1], measures_x[0][0] + 8 * st["d_staff"])
            cl_cands = sorted(
                [x for x in staff_dets[si] if x["cls"].startswith("clef") and float(x.get("conf", 1.0)) >= 0.35 and x["cx"] < cl_lim],
                key=lambda x: x["cx"],
            )
            if cl_cands:
                part_state[si]["clef"] = _clef_tuple(cl_cands[0], st)

        for mx1, mx2 in measures_x:
            mi_local = len(meas_durations)
            g_meas_num = score_meas_idx + mi_local + 1
            # 检测本小节内是否有中途拍号变化
            ts_changed = False
            for si, st in enumerate(sys_st):
                ts_mid = [x for x in staff_dets[si] if x["cls"].startswith("timeSig") and mx1 <= x["cx"] < mx2]
                parsed_mid = _parse_timesig_digits(ts_mid, st)
                if parsed_mid and (mi_local > 0 or parsed_mid != sys_ts):
                    has_explicit_ts = True
                    if parsed_mid != sys_ts:
                        ts_changed = True
                    sys_ts = parsed_mid
                    for pi2 in range(n_parts):
                        part_state[pi2]["time_sig"] = sys_ts
                    break

            num, den = sys_ts
            meas_beats = num * (4.0 / den)

            for pi in range(n_parts):
                m = m21stream.Measure(number=g_meas_num)
                if pi == 0 and sys_idx > 0 and mi_local == 0:
                    m.insert(0.0, m21layout.SystemLayout(isNew=True))
                if g_meas_num == 1:
                    cl_name, cl_c4 = part_state[pi]["clef"]
                    if cl_name == "clefF":
                        m.insert(0.0, m21clef.BassClef())
                    elif cl_name == "clefC":
                        if cl_c4 == 0:
                            m.insert(0.0, m21clef.SopranoClef())
                        elif cl_c4 == 6:
                            m.insert(0.0, m21clef.TenorClef())
                        else:
                            m.insert(0.0, m21clef.AltoClef())
                    else:
                        m.insert(0.0, m21clef.TrebleClef())
                    m.insert(0.0, m21key.KeySignature(part_state[pi]["key_sharps"]))
                    m.insert(0.0, m21meter.TimeSignature(f"{num}/{den}"))
                elif ts_changed:
                    m.insert(0.0, m21meter.TimeSignature(f"{num}/{den}"))
                part_measures[pi].append(m)

            # 第一遍: 解码本小节所有谱表的事件与声部
            voices_by_staff: list[list[list[dict]]] = []
            grace_by_staff: list[list[tuple[float, m21pitch.Pitch]]] = []

            for si, st in enumerate(sys_st):
                d = st["d_staff"]
                mdets = [x for x in staff_dets[si] if mx1 <= x["cx"] < mx2]

                # 小节内按 x 精确应用谱号切换(绝不把小节中后段换谱号错误套用到前面的音符!)
                init_clef = part_state[si]["clef"]
                clef_changes = sorted(
                    [x for x in mdets if x["cls"].startswith("clef") and (mi_local > 0 or x["cx"] > mx1 + 6 * d)],
                    key=lambda x: x["cx"],
                )

                def _clef_at_x(x_pos: float):
                    cur_c = init_clef
                    for cc in clef_changes:
                        if cc["cx"] < x_pos:
                            cur_c = _clef_tuple(cc, st)
                        else:
                            break
                    return cur_c

                if clef_changes:
                    part_state[si]["clef"] = _clef_tuple(clef_changes[-1], st)

                nh_all = [x for x in mdets if x["cls"].startswith("notehead") and "Small" not in x["cls"]]
                nh_grace = [x for x in mdets if x["cls"].startswith("notehead") and "Small" in x["cls"]]
                stems = [
                    s for s in sys_stems
                    if s["x2"] >= mx1 - 0.5 * d and s["x1"] <= mx2 + 0.5 * d
                    and s["y2"] >= st["y_top"] - 4.5 * d and s["y1"] <= st["y_bottom"] + 4.5 * d
                ]
                beams = [b for b in sys_beams if b["x2"] >= mx1 - 0.5 * d and b["x1"] <= mx2 + 0.5 * d]
                flags = [f for f in sys_flags if f["x2"] >= mx1 - 0.5 * d and f["x1"] <= mx2 + 0.5 * d]
                dots = [x for x in mdets if x["cls"] == "augmentationDot"]
                accids = [x for x in mdets if x["cls"] in ACCID_ALTER]
                rests = [x for x in mdets if x["cls"] in REST_DUR]
                tup_b = [x for x in mdets if x["cls"] == "tupletBracket"]
                tup_n = [x for x in mdets if x["cls"].startswith("tuplet") and x["cls"] != "tupletBracket"]
                ottavas = [x for x in mdets if x["cls"] == "ottavaBracket"]

                used_accids: set[int] = set()
                meas_accids: dict[tuple[str, int], float] = {}

                chord_evs = _attach_noteheads_to_chords(nh_all, stems, d)
                chord_evs.sort(key=lambda e: e["x"])
                events = []
                for ev in chord_evs:
                    hs = ev["noteheads"]
                    first_cls = hs[0]["cls"]
                    if "DoubleWhole" in first_cls:
                        base_dur = 8.0
                    elif "Whole" in first_cls:
                        base_dur = 4.0
                    elif "Half" in first_cls:
                        base_dur = 2.0
                    else:
                        base_dur = 1.0
                        if ev["stem"] is not None:
                            nb = _count_beams_on_stem(ev["stem"], beams, ev["stem_dir"], d)
                            if nb > 0:
                                base_dur = 1.0 / (2 ** nb)
                            else:
                                fd = _flag_dur_on_stem(ev["stem"], flags, ev["stem_dir"], d)
                                if fd is not None:
                                    base_dur = fd
                    max_x2 = max(h["x2"] for h in hs)
                    n_dots = _count_dots_for_event(max_x2, [h["cy"] for h in hs], dots, d)
                    if n_dots == 1:
                        base_dur *= 1.5
                    elif n_dots >= 2:
                        base_dur *= 1.75
                    tup = _tuplet_ratio_at(ev["x"], tup_b, tup_n, d)
                    if tup:
                        base_dur *= tup[1] / tup[0]

                    ott = 0
                    for ov in ottavas:
                        if ov["x1"] <= ev["x"] <= ov["x2"]:
                            ott = 12 if ov["cy"] < st["y_top"] else -12
                            break
                    pitches = []
                    for h in hs:
                        exp_alt = _find_accidental_for_nh(h, accids, used_accids, d)
                        p = decode_pitch(
                            h["cy"], st, _clef_at_x(h["cx"]),
                            part_state[si]["key_sharps"], meas_accids,
                            explicit_alter=exp_alt, ottava_semis=ott,
                        )
                        pitches.append(p)
                    ev["pitches"] = pitches
                    ev["dur"] = base_dur
                    events.append(ev)

                for r in rests:
                    rd = REST_DUR[r["cls"]]
                    if rd is None:
                        rd = meas_beats
                    nd = _count_dots_for_event(r["x2"], [r["cy"]], dots, d)
                    if nd == 1:
                        rd *= 1.5
                    elif nd >= 2:
                        rd *= 1.75
                    events.append({
                        "kind": "rest",
                        "is_whole_rest": (r["cls"] == "restWhole"),
                        "x": r["cx"],
                        "cy": r["cy"],
                        "dur": rd,
                        "stem_dir": "none",
                        "noteheads": [],
                    })

                mid_y = 0.5 * (st["y_top"] + st["y_bottom"])
                vlist = _separate_voices(events, meas_beats, d, staff_mid_y=mid_y)
                if has_explicit_ts and g_meas_num > 1:
                    vlist = [_optimize_voice_rhythm_dp(vv, meas_beats) for vv in vlist]
                voices_by_staff.append(vlist)
                # 装饰音先解码音高与 x，稍后吸附到主音符拍位
                gr_list = []
                for gh in nh_grace:
                    exp_alt = _find_accidental_for_nh(gh, accids, used_accids, d)
                    gp = decode_pitch(
                        gh["cy"], st, _clef_at_x(gh["cx"]),
                        part_state[si]["key_sharps"], meas_accids, explicit_alter=exp_alt,
                    )
                    gr_list.append((gh["cx"], gp))
                grace_by_staff.append(gr_list)

            # 过滤系统末尾的空提示条(如警告性调号窄格 55px), 避免多出假小节破坏拍号/对齐
            meas_is_empty = (
                all(len(v) == 0 for voices in voices_by_staff for v in voices)
                and all(len(g) == 0 for g in grace_by_staff)
            )
            if meas_is_empty and (mx2 - mx1) < 5.0 * sys_d:
                for pi in range(n_parts):
                    part_measures[pi].pop()
                continue

            # 第二遍: ECV 跨谱表 x 坐标垂直拍位同步 + 零漂移小节拍数不变量！
            offsets = _align_measure_voices_by_x(voices_by_staff, sys_d, meas_beats)
            declared_ql = _safe_ql(meas_beats)
            clamp_limit = declared_ql if (has_explicit_ts and g_meas_num > 1) else None
            max_end = Fraction(0, 1)
            voice_ends: list[float] = []

            def _clip_ev_dur(off_fr: Fraction, ql_fr: Fraction):
                if clamp_limit is not None:
                    if off_fr >= clamp_limit:
                        return None
                    if off_fr + ql_fr > clamp_limit:
                        return _safe_ql(float(clamp_limit - off_fr))
                return ql_fr

            for si, voices in enumerate(voices_by_staff):
                m = part_measures[si][mi_local]
                meas_onset_x = []

                # 非重叠声道打包: 杜绝同 Voice 内音符时值重叠导致 music21 MusicXML 导出撑长小节!
                lanes: list[list[tuple[Fraction, Fraction, dict]]] = []
                lane_ends: list[Fraction] = []
                for vi, vevs in enumerate(voices):
                    # 确保每个原有 Voice 有对应默认 lane
                    while len(lanes) <= vi:
                        lanes.append([])
                        lane_ends.append(Fraction(0, 1))
                    ev_items = sorted(
                        [(offsets[(si, vi, ei)], ei, ev) for ei, ev in enumerate(vevs)],
                        key=lambda t: t[0],
                    )
                    for off, _ei, ev in ev_items:
                        ql = _clip_ev_dur(off, _safe_ql(ev["dur"]))
                        if ql is None:
                            continue
                        if lane_ends[vi] <= off:
                            target_li = vi
                        else:
                            target_li = next(
                                (li for li, lend in enumerate(lane_ends) if lend <= off),
                                None,
                            )
                            if target_li is None:
                                target_li = len(lanes)
                                lanes.append([])
                                lane_ends.append(Fraction(0, 1))
                        lanes[target_li].append((off, ql, ev))
                        lane_ends[target_li] = off + ql
                lanes = [ln for ln in lanes if ln]

                if len(lanes) <= 1:
                    for off, ql, ev in (lanes[0] if lanes else []):
                        ev_c = {**ev, "dur": float(ql)}
                        obj = _make_m21_element(ev_c)
                        m.insert(off, obj)
                        if ev["kind"] == "chord":
                            sys_onset_map.append((ev["x"], si, g_meas_num, float(off), obj))
                            meas_onset_x.append((ev["x"], off))
                            total_notes += len(ev["pitches"])
                        if off + ql > max_end:
                            max_end = off + ql
                    if lanes:
                        v_end = max(o + q for o, q, _e in lanes[0])
                        if any(not e.get("is_whole_rest") for _o, _q, e in lanes[0]) and v_end > 0:
                            voice_ends.append(float(v_end))
                else:
                    for li, ln in enumerate(lanes):
                        v = m21stream.Voice(id=str(li + 1))
                        v_end = Fraction(0, 1)
                        v_has_non_whole_rest = False
                        for off, ql, ev in ln:
                            ev_c = {**ev, "dur": float(ql)}
                            obj = _make_m21_element(ev_c)
                            v.insert(off, obj)
                            if ev["kind"] == "chord":
                                sys_onset_map.append((ev["x"], si, g_meas_num, float(off), obj))
                                meas_onset_x.append((ev["x"], off))
                                total_notes += len(ev["pitches"])
                            if not ev.get("is_whole_rest"):
                                v_has_non_whole_rest = True
                            if off + ql > v_end:
                                v_end = off + ql
                            if off + ql > max_end:
                                max_end = off + ql
                        if v_has_non_whole_rest and v_end > 0:
                            voice_ends.append(float(v_end))
                        m.insert(0, v)

                # 把装饰音吸附到最近主音符拍位(而不是全堆在 0.0!)
                for gx, gp in grace_by_staff[si]:
                    goff = min(meas_onset_x, key=lambda t: abs(t[0] - gx))[1] if meas_onset_x else Fraction(0, 1)
                    gn = m21note.Note(gp).getGrace()
                    m.insert(goff, gn)
                    total_notes += 1

            # 零漂移小节长度推进: 有显式拍号时第 1 小节允许弱起(< declared),后续严格推进 declared_ql!
            actual_ql = max_end if max_end > 0 else declared_ql
            if voice_ends:
                raw_measure_ends.append(float(np.median(voice_ends)))
            if has_explicit_ts:
                if g_meas_num == 1 and Fraction(0, 1) < actual_ql < declared_ql:
                    meas_durations.append(actual_ql)
                else:
                    meas_durations.append(declared_ql)
            else:
                meas_durations.append(actual_ql)

        # 吸附本系统的力度记号与渐强渐弱 hairpin
        if sys_onset_map:
            sys_onset_map.sort(key=lambda t: t[0])

            def _snap_x(x_val: float):
                return min(sys_onset_map, key=lambda t: abs(t[0] - x_val))

            letter_boxes = [
                (d["cls"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"], d["cx"], d["cy"])
                for d in sys_dets
                if d["cls"].startswith("dynamic") and "Hairpin" not in d["cls"]
            ]
            dyn_glyphs = _group_letter_dynamics(letter_boxes, {}, skip_nms=True)
            for g in dyn_glyphs:
                gx = g["x"] + 0.5 * g["w"]
                _, si, mn, off, _el = _snap_x(gx)
                mi_local = mn - score_meas_idx - 1
                if 0 <= mi_local < len(part_measures[0]):
                    part_measures[0][mi_local].insert(_safe_ql(off), m21dyn.Dynamic(g["value"]))
                    total_dyns += 1

            # hairpin 强制起止锚点落在同一个 Part 上，彻底消除 music21 MusicXML <wedge> 导入警告!
            p0_onsets = [t for t in sys_onset_map if t[1] == 0]
            if p0_onsets:
                hp_target_part = 0
                hp_onsets = p0_onsets
            else:
                cnt_by_part: dict[int, int] = defaultdict(int)
                for t in sys_onset_map:
                    cnt_by_part[t[1]] += 1
                hp_target_part = max(cnt_by_part, key=cnt_by_part.get)
                hp_onsets = [t for t in sys_onset_map if t[1] == hp_target_part]

            for hp in sys_dets:
                if hp["cls"] not in ("dynamicCrescendoHairpin", "dynamicDiminuendoHairpin"):
                    continue
                if not hp_onsets:
                    continue
                _, _si1, mn1, off1, el1 = min(hp_onsets, key=lambda t: abs(t[0] - hp["x1"]))
                _, _si2, mn2, off2, el2 = min(hp_onsets, key=lambda t: abs(t[0] - hp["x2"]))
                if (mn1, off1) > (mn2, off2):
                    mn1, off1, el1, mn2, off2, el2 = mn2, off2, el2, mn1, off1, el1
                mi1 = mn1 - score_meas_idx - 1
                if 0 <= mi1 < len(part_measures[hp_target_part]):
                    w_cls = m21dyn.Crescendo if "Cresc" in hp["cls"] else m21dyn.Diminuendo
                    # 同时要求起止元素同 activeSite(同声部)或跨小节，彻底杜绝 music21 <backup> 导致 stop 出现在 start 之前!
                    same_voice = (el1 is not None and el2 is not None and el1.activeSite is el2.activeSite)
                    if (
                        el1 is not None and el2 is not None and el1 is not el2
                        and (mn1 < mn2 or (mn1 == mn2 and off1 < off2 and same_voice))
                    ):
                        # 再确保跨小节时 music21 序列化顺序也为 el1 先于 el2
                        if mn1 == mn2 and float(el1.offset) >= float(el2.offset):
                            continue
                        w = w_cls([el1, el2])
                        parts[hp_target_part].insert(0, w)
                        total_hps += 1
                    else:
                        continue

        # 按精确全局拍位插入各小节(绝对保证所有 Part 同小节对齐零漂移!)
        for mi_local in range(len(meas_durations)):
            mdur = meas_durations[mi_local]
            for pi in range(n_parts):
                parts[pi].insert(global_beat, part_measures[pi][mi_local])
            global_beat += mdur
        score_meas_idx += len(meas_durations)

    # 跨页自动推断拍号: 当整页未印拍号(如第 2+ 页)时，按各声部中位拍数投票推断标准拍号并重跑!
    if not has_explicit_ts and len(raw_measure_ends) >= 3:
        med_b = float(np.median(raw_measure_ends))
        std_map = [
            (2.0, (2, 4)), (3.0, (3, 4)), (4.0, (4, 4)),
            (1.5, (3, 8)), (6.0, (3, 2)), (4.5, (9, 8)),
        ]
        pref_order = {(4, 4): 3, (3, 4): 2, (2, 4): 1}
        valid_cands = []
        for tb, ts in std_map:
            agree = sum(1 for x in raw_measure_ends if abs(x - tb) <= 0.35)
            ratio = agree / len(raw_measure_ends)
            if ts == (9, 8):
                ok = ratio >= 0.75 and abs(med_b - tb) <= 0.25
            else:
                ok = ratio >= 0.45 and abs(med_b - tb) <= 0.55
            if ok:
                valid_cands.append((agree, -abs(med_b - tb), pref_order.get(ts, 0), ts))
        if valid_cands:
            valid_cands.sort(reverse=True)
            inferred_ts = valid_cands[0][3]
            return reconstruct_score(
                gray, dets,
                default_time_sig=inferred_ts,
                _force_explicit_ts=True,
                initial_state=initial_state,
                vector_hints=vector_hints,
            )

    score = m21stream.Score()
    for p in parts:
        score.insert(0, p)

    # 若检测到 brace 覆盖多谱表，添加钢琴大谱表 StaffGroup
    if n_parts >= 2 and any(sys_braced_pairs):
        try:
            score.insert(0, m21layout.StaffGroup(parts[:2], name="Piano", symbol="brace"))
        except Exception:
            pass

    diag = {
        "systems": len(systems),
        "parts": n_parts,
        "measures": score_meas_idx,
        "notes": total_notes,
        "dynamics": total_dyns,
        "hairpins": total_hps,
        "final_state": {
            "part_state": [dict(ps) for ps in part_state],
            "has_explicit_ts": bool(has_explicit_ts),
        },
    }
    return score, diag


def reconstruct_to_musicxml(image_path: str | Path, dets: list[dict], out_path: str | Path) -> dict:
    from omr.io import imread_gray
    gray = imread_gray(image_path)
    if gray is None:
        raise ValueError(f"无法读取图像: {image_path}")
    score, diag = reconstruct_score(gray, dets)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        score.write("musicxml", out)
    except Exception:
        score.write("musicxml", out, makeNotation=False)
    diag["musicxml"] = str(out)
    return diag
