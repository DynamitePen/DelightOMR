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
    bar as m21bar,
    beam as m21beam,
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
    spanner as m21spanner,
    stream as m21stream,
    tie as m21tie,
)

from omr.dynamics import group_letter_dynamics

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
PITCH_CLEFS = frozenset(CLEF_BOTTOM_DIATONIC.keys())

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

    sys_connector_spans: list[list[tuple[int, ...]]] = []
    for sys_st in systems:
        spans: list[tuple[int, ...]] = []
        for br in braces:
            cov = sorted({
                i for i, st in enumerate(sys_st)
                if br["y1"] - 15 <= st["y_top"] <= br["y2"] + 15
                or br["y1"] - 15 <= st["y_bottom"] <= br["y2"] + 15
            })
            if len(cov) >= 2:
                spans.append(tuple(cov))
        sys_connector_spans.append(spans)
    return systems, sys_connector_spans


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


def _barline_stroke_runs(
    dark: np.ndarray,
    sys_st: list[dict],
    x_lo: int,
    x_hi: int,
) -> list[tuple[int, int, int]]:
    """Return contiguous vertical stroke column runs [(a, b, width), ...] spanning the system."""
    if dark is None or dark.size == 0 or not sys_st:
        return []
    H, W = dark.shape
    xl = max(0, int(x_lo))
    xr = min(W - 1, int(x_hi))
    if xr < xl:
        return []
    n_st = len(sys_st)
    min_cov = 0.85 if n_st == 1 else 0.78
    need_st = 1 if n_st == 1 else (2 if n_st == 2 else max(2, int(math.ceil(0.6 * n_st))))
    d_med = float(np.median([s["d_staff"] for s in sys_st]))
    max_w = max(12, int(round(0.95 * d_med)))

    st_spans = []
    for st in sys_st:
        ya = max(0, int(round(st["y_top"])) + 1)
        yb = min(H, int(round(st["y_bottom"])) - 1)
        if yb > ya + 2:
            st_spans.append((ya, yb))
    if not st_spans:
        return []

    cols: list[int] = []
    for x in range(xl, xr + 1):
        hits = sum(1 for ya, yb in st_spans if float(dark[ya:yb, x].mean()) >= min_cov)
        if hits >= min(need_st, len(st_spans)):
            cols.append(x)
    if not cols:
        return []

    runs: list[tuple[int, int, int]] = []
    a = b = cols[0]
    for x in cols[1:]:
        if x == b + 1:
            b = x
        else:
            w = b - a + 1
            if 1 <= w <= max_w:
                runs.append((a, b, w))
            a = b = x
    w = b - a + 1
    if 1 <= w <= max_w:
        runs.append((a, b, w))
    return runs


def _has_repeat_dots_side(
    dark: np.ndarray | None,
    sys_st: list[dict],
    x_edge: float,
    side: str,
    d: float,
    repeat_dot_dets: list[dict] | None,
    notehead_dets: list[dict] | None,
) -> bool:
    """Detect repeat double-dots strictly to the left or right of a barline edge.

    Combines YOLO `repeatDot` (class 2) detections with deterministic 4-space ink signature
    (ink in inner spaces 2 & 3 at same x, clean white in outer spaces 1 & 4, excluding noteheads).
    """
    if side == "left":
        bx1 = x_edge - 1.35 * d
        bx2 = x_edge - 0.15 * d
    else:
        bx1 = x_edge + 0.15 * d
        bx2 = x_edge + 1.35 * d

    # Channel 1: YOLO repeatDot detections
    n_yolo = 0
    if repeat_dot_dets:
        for rd in repeat_dot_dets:
            if float(rd.get("conf", 1.0)) < 0.30:
                continue
            rcx, rcy = float(rd["cx"]), float(rd["cy"])
            if bx1 <= rcx <= bx2:
                if any(float(st["y_top"]) - 0.3 * d <= rcy <= float(st["y_bottom"]) + 0.3 * d for st in sys_st):
                    n_yolo += 1
    if n_yolo >= 2:
        return True

    # Channel 2: deterministic 4-space subpixel ink signature
    n_ink_st = 0
    if dark is not None and dark.size > 0 and sys_st:
        H, W = dark.shape
        x_lo = max(0, int(round(bx1)))
        x_hi = min(W - 1, int(round(bx2)))
        if x_hi >= x_lo:
            for st in sys_st:
                ds = max(4.0, float(st["d_staff"]))
                yt = float(st["y_top"])
                yb = float(st["y_bottom"])
                # Exclude columns overlapping detected noteheads on this staff
                blocked = np.zeros(x_hi - x_lo + 1, dtype=bool)
                if notehead_dets:
                    for nh in notehead_dets:
                        if float(nh["y1"]) - 0.5 * ds <= yb and float(nh["y2"]) + 0.5 * ds >= yt:
                            na = max(x_lo, int(math.floor(float(nh["x1"]) - 1.0)))
                            nb = min(x_hi, int(math.ceil(float(nh["x2"]) + 1.0)))
                            if nb >= na:
                                blocked[na - x_lo : nb - x_lo + 1] = True

                def _band(center_y: float, half_h: float):
                    y1 = max(0, int(round(center_y - half_h)))
                    y2 = min(H, max(y1 + 1, int(round(center_y + half_h))))
                    return dark[y1:y2, x_lo : x_hi + 1]

                sp1 = _band(yt + 0.50 * ds, 0.22 * ds)
                sp2 = _band(yt + 1.50 * ds, 0.24 * ds)
                sp3 = _band(yt + 2.50 * ds, 0.24 * ds)
                sp4 = _band(yt + 3.50 * ds, 0.22 * ds)
                if sp1.size == 0 or sp2.size == 0 or sp3.size == 0 or sp4.size == 0:
                    continue

                # Candidate columns where both inner spaces have strong ink and outer spaces are clean
                hit_cols = []
                for idx_c in range(x_hi - x_lo + 1):
                    if blocked[idx_c]:
                        continue
                    p2 = float(sp2[:, idx_c].max())
                    p3 = float(sp3[:, idx_c].max())
                    m1 = float(sp1[:, idx_c].mean())
                    m4 = float(sp4[:, idx_c].mean())
                    if p2 >= 0.35 and p3 >= 0.35 and m1 < 0.12 and m4 < 0.12:
                        hit_cols.append(idx_c)
                if not hit_cols:
                    continue
                # Group contiguous x-runs and verify dot-like width (not a stem or wide accidental)
                min_rw = max(2, int(round(0.12 * ds)))
                max_rw = max(6, int(round(0.60 * ds)))
                ra = rb = hit_cols[0]
                matched = False
                for c_i in hit_cols[1:] + [None]:
                    if c_i is not None and c_i == rb + 1:
                        rb = c_i
                    else:
                        rw = rb - ra + 1
                        if min_rw <= rw <= max_rw:
                            # Also check the outer margin across the whole run is clean white
                            m1_run = float(sp1[:, ra : rb + 1].mean())
                            m4_run = float(sp4[:, ra : rb + 1].mean())
                            if m1_run < 0.12 and m4_run < 0.12:
                                matched = True
                                break
                        if c_i is not None:
                            ra = rb = c_i
                if matched:
                    n_ink_st += 1

    if n_yolo >= 1 and n_ink_st >= 1:
        return True
    need_ink = 1 if len(sys_st) == 1 else max(1, int(math.ceil(0.6 * len(sys_st))))
    return n_ink_st >= need_ink


def _classify_barline_geom(
    dark: np.ndarray | None,
    sys_st: list[dict],
    x_bar: float,
    d: float,
    repeat_dot_dets: list[dict] | None,
    notehead_dets: list[dict] | None,
    thin_ref_w: float | None = None,
) -> str:
    """Classify a barline at `x_bar` into: regular|double|final|repeat_start|repeat_end|repeat_both."""
    if dark is None or dark.size == 0:
        dl = _has_repeat_dots_side(None, sys_st, x_bar, "left", d, repeat_dot_dets, notehead_dets)
        dr = _has_repeat_dots_side(None, sys_st, x_bar, "right", d, repeat_dot_dets, notehead_dets)
        if dl and dr:
            return "repeat_both"
        if dl:
            return "repeat_end"
        if dr:
            return "repeat_start"
        return "regular"

    strokes = _barline_stroke_runs(
        dark, sys_st,
        int(round(x_bar - 1.9 * d)),
        int(round(x_bar + 1.9 * d)),
    )
    if not strokes:
        return "regular"

    w_thin = float(thin_ref_w) if (thin_ref_w is not None and thin_ref_w > 0) else float(min(w for _, _, w in strokes))
    thick_abs = max(4.0, 0.26 * d)

    def _is_thick(w: int) -> bool:
        return float(w) >= thick_abs and (len(strokes) == 1 or float(w) >= max(w_thin + 2.0, 1.65 * w_thin))

    any_thick = any(_is_thick(w) for _, _, w in strokes)
    # Only check repeat dots when there are >= 2 vertical strokes OR a thick barline stroke
    if len(strokes) >= 2 or any_thick:
        x_left_edge = float(strokes[0][0])
        x_right_edge = float(strokes[-1][1])
        dots_l = _has_repeat_dots_side(dark, sys_st, x_left_edge, "left", d, repeat_dot_dets, notehead_dets)
        dots_r = _has_repeat_dots_side(dark, sys_st, x_right_edge, "right", d, repeat_dot_dets, notehead_dets)
        if dots_l and dots_r:
            return "repeat_both"
        if dots_l:
            return "repeat_end"
        if dots_r:
            return "repeat_start"

    if len(strokes) >= 2:
        # Check adjacent stroke pairs within normal barline spacing (<= 1.6 * d for double-repeat :||:)
        for i in range(len(strokes) - 1, 0, -1):
            a1, b1, w1 = strokes[i - 1]
            a2, b2, w2 = strokes[i]
            gap = a2 - b1 - 1
            if gap < 1 or (b2 - a1) > 1.6 * d:
                continue
            if float(w2) >= thick_abs and float(w2) >= max(float(w1) + 2.0, 1.65 * float(w1)):
                return "final"
            if float(w1) < thick_abs and float(w2) < thick_abs and 2 <= gap <= 0.85 * d:
                return "double"
    return "regular"


def _detect_opening_repeat_start(
    dark: np.ndarray | None,
    sys_st: list[dict],
    x_scan_lo: float,
    x_scan_hi: float,
    d: float,
    repeat_dot_dets: list[dict] | None,
    notehead_dets: list[dict] | None,
    thin_ref_w: float | None = None,
) -> bool:
    """Detect a system-opening `|:` repeat-start inside [x_scan_lo, x_scan_hi]."""
    if dark is None or dark.size == 0 or x_scan_hi <= x_scan_lo:
        return False
    strokes = _barline_stroke_runs(dark, sys_st, int(round(x_scan_lo)), int(round(x_scan_hi)))
    if not strokes:
        return False
    w_thin = float(thin_ref_w) if (thin_ref_w is not None and thin_ref_w > 0) else float(min(w for _, _, w in strokes))
    thick_abs = max(4.0, 0.26 * d)
    for i, (a1, b1, w1) in enumerate(strokes):
        # Match either a thick+thin pair or a single thick stroke with right repeat dots
        is_pair = (
            i + 1 < len(strokes)
            and (strokes[i + 1][0] - b1 - 1) <= 0.85 * d
            and float(w1) >= thick_abs
            and float(w1) >= max(float(strokes[i + 1][2]) + 2.0, 1.65 * float(strokes[i + 1][2]))
        )
        is_thick_single = float(w1) >= thick_abs and float(w1) >= max(w_thin + 2.0, 1.65 * w_thin)
        if not (is_pair or is_thick_single):
            continue
        x_right = float(strokes[i + 1][1] if is_pair else b1)
        if _has_repeat_dots_side(dark, sys_st, x_right, "right", d, repeat_dot_dets, notehead_dets):
            return True
    return False


def _apply_system_special_barlines(
    dark: np.ndarray | None,
    sys_st: list[dict],
    kept_measures_x: list[tuple[float, float]],
    part_measures: list[list[m21stream.Measure]],
    sys_d: float,
    repeat_dots: list[dict] | None,
    sys_nh: list[dict] | None,
    hdr_end_x_first: float | None = None,
    opening_repeat_override: bool = False,
) -> list[tuple[int, str, str]]:
    """Classify and apply MusicXML <barline>/<repeat> marks across all parts in sync."""
    if not kept_measures_x or not part_measures or not part_measures[0]:
        return []
    M = min(len(kept_measures_x), len(part_measures[0]))
    n_parts = len(part_measures)
    applied: list[tuple[int, str, str]] = []

    # Estimate reference thin barline width across interior boundaries
    thin_cands: list[int] = []
    if dark is not None and dark.size > 0 and M >= 2:
        for i in range(M - 1):
            xr = kept_measures_x[i][1]
            runs = _barline_stroke_runs(dark, sys_st, int(round(xr - 0.8 * sys_d)), int(round(xr + 0.8 * sys_d)))
            if len(runs) == 1:
                thin_cands.append(runs[0][2])
    if thin_cands:
        thin_ref_w = float(min(max(1, int(round(np.median(thin_cands)))), max(3, int(round(0.22 * sys_d)))))
    else:
        thin_ref_w = None

    # Opening `|:` repeat-start on measure 0
    m0_x1, m0_x2 = kept_measures_x[0]
    open_rep = opening_repeat_override
    if not open_rep:
        if _classify_barline_geom(dark, sys_st, m0_x1, sys_d, repeat_dots, sys_nh, thin_ref_w=thin_ref_w) in (
            "repeat_start", "repeat_both"
        ):
            open_rep = True
        else:
            x_lo = (hdr_end_x_first - 0.5 * sys_d) if hdr_end_x_first is not None else (m0_x1 + 1.5 * sys_d)
            first_nh_xs = [
                float(nh["x1"]) for nh in (sys_nh or [])
                if m0_x1 <= float(nh["cx"]) < m0_x2
            ]
            x_hi = (min(first_nh_xs) - 0.3 * sys_d) if first_nh_xs else min(m0_x2 - 0.5 * sys_d, m0_x1 + 16.0 * sys_d)
            if x_hi > x_lo + 0.4 * sys_d:
                open_rep = _detect_opening_repeat_start(dark, sys_st, x_lo, x_hi, sys_d, repeat_dots, sys_nh, thin_ref_w=thin_ref_w)
    if open_rep:
        mn0 = int(part_measures[0][0].number)
        for pi in range(n_parts):
            part_measures[pi][0].leftBarline = m21bar.Repeat(direction="start")
        applied.append((mn0, "left", "repeat_start"))

    # Right boundary of every measure (and left boundary of next measure for |: / :|:)
    for i in range(M):
        xr = kept_measures_x[i][1]
        btype = _classify_barline_geom(dark, sys_st, xr, sys_d, repeat_dots, sys_nh, thin_ref_w=thin_ref_w)
        if btype == "regular":
            continue
        mn = int(part_measures[0][i].number)
        if btype == "final":
            for pi in range(n_parts):
                part_measures[pi][i].rightBarline = m21bar.Barline("final")
            applied.append((mn, "right", "final"))
        elif btype == "double":
            for pi in range(n_parts):
                part_measures[pi][i].rightBarline = m21bar.Barline("double")
            applied.append((mn, "right", "double"))
        elif btype == "repeat_end":
            for pi in range(n_parts):
                part_measures[pi][i].rightBarline = m21bar.Repeat(direction="end")
            applied.append((mn, "right", "repeat_end"))
        elif btype == "repeat_start":
            if i + 1 < M:
                mn_n = int(part_measures[0][i + 1].number)
                for pi in range(n_parts):
                    part_measures[pi][i + 1].leftBarline = m21bar.Repeat(direction="start")
                applied.append((mn_n, "left", "repeat_start"))
        elif btype == "repeat_both":
            for pi in range(n_parts):
                part_measures[pi][i].rightBarline = m21bar.Repeat(direction="end")
            applied.append((mn, "right", "repeat_end"))
            if i + 1 < M:
                mn_n = int(part_measures[0][i + 1].number)
                for pi in range(n_parts):
                    part_measures[pi][i + 1].leftBarline = m21bar.Repeat(direction="start")
                applied.append((mn_n, "left", "repeat_start"))
    return applied


def _nms_1d_x(dets: list[dict], min_dx: float) -> list[dict]:
    if len(dets) <= 1:
        return list(dets)
    ordered = sorted(dets, key=lambda x: float(x.get("conf", 1.0)), reverse=True)
    kept: list[dict] = []
    for d_cur in ordered:
        cx = float(d_cur["cx"])
        if any(abs(cx - float(k["cx"])) <= min_dx for k in kept):
            continue
        kept.append(d_cur)
    kept.sort(key=lambda x: float(x["cx"]))
    return kept


def _attach_pedals_for_system(
    parts: list[m21stream.Part],
    sys_exprs: list[dict],
    sys_onsets_by_part: list[list[tuple[float, int, float, object]]],
    sys_d: float,
) -> int:
    """Attach MusicXML <pedal> marks (`Ped.` / `*`) onto the bottom-most non-empty staff."""
    if not parts or not sys_exprs or not sys_onsets_by_part:
        return 0
    ped_pi = None
    for pi in range(min(len(parts), len(sys_onsets_by_part)) - 1, -1, -1):
        if sys_onsets_by_part[pi]:
            ped_pi = pi
            break
    if ped_pi is None:
        return 0
    onsets = sorted(sys_onsets_by_part[ped_pi], key=lambda t: (t[0], t[1], t[2]))
    if not onsets:
        return 0

    ped_starts = _nms_1d_x(
        [x for x in sys_exprs if x["cls"] == "keyboardPedalPed" and float(x.get("conf", 1.0)) >= 0.35],
        1.2 * sys_d,
    )
    ped_stops = _nms_1d_x(
        [x for x in sys_exprs if x["cls"] == "keyboardPedalUp" and float(x.get("conf", 1.0)) >= 0.35],
        1.2 * sys_d,
    )
    if not ped_starts:
        return 0

    used_stops: set[int] = set()
    inserted = 0
    for idx, ps in enumerate(ped_starts):
        ps_x = float(ps["cx"])
        next_start_x = float(ped_starts[idx + 1]["cx"]) if idx + 1 < len(ped_starts) else float("inf")
        _x1, mn1, off1, el1 = min(onsets, key=lambda t: abs(t[0] - ps_x))
        if el1 is None:
            continue

        # Pair with earliest unused pedal-up `*` before the next `Ped.`
        stop_idx = None
        for si_p, pe in enumerate(ped_stops):
            if si_p in used_stops:
                continue
            pe_x = float(pe["cx"])
            if ps_x - 0.3 * sys_d <= pe_x < next_start_x - 0.3 * sys_d:
                stop_idx = si_p
                break

        el2 = None
        mn2, off2 = mn1, off1
        if stop_idx is not None:
            used_stops.add(stop_idx)
            pe_x = float(ped_stops[stop_idx]["cx"])
            after_cands = [t for t in onsets if (t[1], t[2]) >= (mn1, off1)]
            if after_cands:
                _x2, mn2, off2, el2 = min(after_cands, key=lambda t: abs(t[0] - pe_x))
        else:
            # No explicit `*` before next `Ped.` or end of system: span to last onset before next `Ped.`
            if math.isfinite(next_start_x):
                span_cands = [t for t in onsets if t[0] < next_start_x - 0.3 * sys_d and (t[1], t[2]) > (mn1, off1)]
            else:
                span_cands = [t for t in onsets if t[1] == mn1 and t[2] > off1]
            if span_cands:
                _x2, mn2, off2, el2 = span_cands[-1]

        # Guard against same-measure different-voice <backup> ordering inversion
        if el2 is not None and mn2 == mn1 and el1.activeSite is not el2.activeSite:
            same_site = [
                t for t in onsets
                if t[1] == mn1 and t[2] > off1 and t[3] is not None and t[3].activeSite is el1.activeSite
            ]
            if same_site:
                target_x = float(ped_stops[stop_idx]["cx"]) if stop_idx is not None else (onsets[-1][0] if not math.isfinite(next_start_x) else next_start_x)
                _x2, mn2, off2, el2 = min(same_site, key=lambda t: abs(t[0] - target_x))
            else:
                el2 = None

        if el2 is not None and el2 is not el1 and (mn2, off2) > (mn1, off1):
            span_els = [el1, el2]
        else:
            span_els = [el1]
        try:
            parts[ped_pi].insert(0, m21expr.PedalMark(span_els, pedalForm=m21expr.PedalForm.Symbol))
            inserted += 1
        except Exception:
            pass
    return inserted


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


def make_clef_tuple(c_det: dict, staff: dict) -> tuple[str, int | None]:
    """将检测到的谱号框归一化为 `(clef_cls, c4_step)` 元组（C 谱号对齐 Soprano/Alto/Tenor）。"""
    if c_det["cls"] == "clefC":
        raw_step = (staff["y_bottom"] - c_det["cy"]) / (0.5 * staff["d_staff"])
        c4_step = min((0, 4, 6), key=lambda k: abs(raw_step - k))
        return ("clefC", c4_step)
    return (c_det["cls"], None)


def make_m21_clef(clef_tuple: tuple[str, int | None]) -> m21clef.Clef:
    """将 `(clef_cls, c4_step)` 元组实例化为标准 `music21.clef.Clef`。"""
    cl_name, cl_c4 = clef_tuple
    if cl_name == "clefF":
        return m21clef.BassClef()
    if cl_name == "clefC":
        if cl_c4 == 0:
            return m21clef.SopranoClef()
        if cl_c4 == 6:
            return m21clef.TenorClef()
        return m21clef.AltoClef()
    return m21clef.TrebleClef()


def _filter_dynamic_letter_boxes(
    sys_exprs: list[dict],
    sy1_sys: float,
    sy2_sys: float,
    sys_d: float,
) -> list[tuple]:
    """过滤掉非力度字形的扁平噪点/页眉误检框（如高 < 0.55*d、宽高比极端、或远离系统边距）。"""
    d = max(4.0, float(sys_d))
    out: list[tuple] = []
    for det in sys_exprs:
        cls = str(det.get("cls", ""))
        if not (cls.startswith("dynamic") and "Hairpin" not in cls):
            continue
        x1, y1, x2, y2 = float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"])
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cy = float(det["cy"])
        if h < 0.55 * d:
            continue
        if (w / h) > 2.8 or (h / w) > 4.5:
            continue
        if cy < sy1_sys - 4.5 * d or cy > sy2_sys + 4.5 * d:
            continue
        out.append((cls, float(det["conf"]), x1, y1, x2, y2, float(det["cx"]), cy))
    return out


def _dedup_hairpins(exprs: list[dict], sys_d: float) -> list[dict]:
    """跨类 hairpin NMS（防止扁平渐强/渐弱双检叠在一起渲染），按 x1 升序返回。"""
    raw_hps = sorted(
        [hp for hp in exprs if hp["cls"] in ("dynamicCrescendoHairpin", "dynamicDiminuendoHairpin")],
        key=lambda x: float(x.get("conf", 1.0)),
        reverse=True,
    )
    kept: list[dict] = []
    for hp in raw_hps:
        w1 = max(1.0, float(hp["x2"]) - float(hp["x1"]))
        if any(
            max(0.0, min(float(hp["x2"]), float(kh["x2"])) - max(float(hp["x1"]), float(kh["x1"])))
            >= 0.45 * min(w1, max(1.0, float(kh["x2"]) - float(kh["x1"])))
            and abs(float(hp["cy"]) - float(kh["cy"])) <= 4.0 * sys_d
            for kh in kept
        ):
            continue
        kept.append(hp)
    kept.sort(key=lambda x: float(x["x1"]))
    return kept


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

    key_alt = _key_alter_map(key_sharps)[letter]
    prev_alt = measure_accids.get((letter, octave), key_alt)
    if explicit_alter is not None:
        alter = explicit_alter
        measure_accids[(letter, octave)] = alter
        # 显式检出的还原号(♮)必须保留显示，避免反渲染丢失重要还原提示
        need_display = (alter != prev_alt) or (explicit_alter == 0.0)
    else:
        alter = prev_alt
        need_display = False

    p = m21pitch.Pitch(f"{letter}{octave}")
    if alter != 0.0:
        acc = m21pitch.Accidental(alter)
        acc.displayStatus = need_display
        p.accidental = acc
    elif need_display:
        acc = m21pitch.Accidental("natural")
        acc.displayStatus = True
        p.accidental = acc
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
            # 符干 x 必须紧贴音符头左右边缘或中心（收紧到 0.62*d，防止密集 32 分音阶误并成和弦）
            dx = min(abs(s["cx"] - h["x1"]), abs(s["cx"] - h["x2"]), abs(s["cx"] - h["cx"]))
            if dx > 0.62 * d:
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
        # 若同一符干上出现横向跨度过大的音符头 (>1.35*d，即使二度挂干也不超过 ~1.15*d)，将远端异常头拆回独立事件
        if len(hs) >= 2:
            hs_sorted = sorted(hs, key=lambda z: abs(z["cx"] - s["cx"]))
            kept = [hs_sorted[0]]
            for cand in hs_sorted[1:]:
                if all(abs(cand["cx"] - k["cx"]) <= 1.35 * d for k in kept):
                    kept.append(cand)
                else:
                    stemless.append(cand)
            hs = kept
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

    # 相反符杆同音/和弦保护：未被主循环占用的高置信符杆若贴着已有音符头且方向相反，补建第二声部事件！
    assigned_stems = set(stem_groups.keys())
    nh_primary_dirs: dict[int, set[str]] = defaultdict(set)
    for ev in events:
        if ev.get("stem_dir") in ("up", "down"):
            for h in ev["noteheads"]:
                nh_primary_dirs[id(h)].add(ev["stem_dir"])

    for si, s_orph in enumerate(stems):
        if si in assigned_stems or float(s_orph.get("conf", 1.0)) < 0.40:
            continue
        mid_s = 0.5 * (s_orph["y1"] + s_orph["y2"])
        best_h = None
        best_dx = 1e9
        best_dir = None
        for h in nh_list:
            dx = min(abs(s_orph["cx"] - h["x1"]), abs(s_orph["cx"] - h["x2"]), abs(s_orph["cx"] - h["cx"]))
            if dx > 0.62 * d:
                continue
            if h["cy"] < s_orph["y1"] - 1.1 * d or h["cy"] > s_orph["y2"] + 1.1 * d:
                continue
            orph_dir = "up" if mid_s < h["cy"] else "down"
            opp_dir = "down" if orph_dir == "up" else "up"
            pdirs = nh_primary_dirs.get(id(h), set())
            if opp_dir in pdirs and orph_dir not in pdirs:
                if dx < best_dx:
                    best_dx = dx
                    best_h = h
                    best_dir = orph_dir
        if best_h is not None and best_dir is not None:
            events.append({
                "kind": "chord",
                "x": best_h["cx"],
                "noteheads": [best_h],
                "stem": s_orph,
                "stem_dir": best_dir,
            })
            nh_primary_dirs[id(best_h)].add(best_dir)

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


def _count_beams_on_stem(
    stem: dict,
    beams: list[dict],
    stem_dir: str,
    d: float,
    dark: np.ndarray | None = None,
    staff: dict | None = None,
) -> int:
    sx = stem["cx"]
    sy1, sy2 = stem["y1"], stem["y2"]
    mid_s = 0.5 * (sy1 + sy2)
    # 只统计落在符干外半侧(靠近符干尖端)的符杠，避免同谱表异声部符杠串扰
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
    # 同时去重(a)水平相邻接续段 与 (b)高度重叠的同一条符杠重复框，保留平行多层斜杠！
    hits.sort(key=lambda b: (b["cy"], b["x1"]))
    uniq: list[dict] = []
    for b in hits:
        merged = False
        bw = max(1.0, b["x2"] - b["x1"])
        for u in uniq:
            uw = max(1.0, u["x2"] - u["x1"])
            h_ov = max(0.0, min(b["x2"], u["x2"]) - max(b["x1"], u["x1"]))
            cy_diff = abs(b["cy"] - u["cy"])
            if (h_ov < 0.30 * min(bw, uw) and cy_diff <= 0.48 * d) or (
                h_ov >= 0.65 * min(bw, uw) and cy_diff <= 0.30 * d
            ):
                merged = True
                break
        if not merged:
            uniq.append(b)

    nb = min(4, len(uniq))
    # 墨迹条带复核：当 YOLO 把双/三层密集符杠框成单个厚框时，按像素垂直黑带厚度计数修正！
    if dark is not None and dark.size > 0 and nb == 1:
        u0 = uniq[0]
        if (float(u0["y2"]) - float(u0["y1"])) >= 1.15 * d:
            H_d, W_d = dark.shape
            hw = max(1, int(round(0.12 * d)))
            min_thick = max(2, int(round(0.24 * d)))
            if stem_dir == "up":
                ry1 = max(0, int(round(tip_y - 0.4 * d)))
                ry2 = min(H_d, int(round(tip_y + 2.5 * d)))
            else:
                ry1 = max(0, int(round(tip_y - 2.5 * d)))
                ry2 = min(H_d, int(round(tip_y + 0.4 * d)))
            if ry2 > ry1 + min_thick:
                best_runs = 0
                for dx_off in (-0.38 * d, 0.38 * d):
                    xc = int(round(sx + dx_off))
                    xl, xr = max(0, xc - hw), min(W_d, xc + hw + 1)
                    if xr <= xl:
                        continue
                    prof = dark[ry1:ry2, xl:xr].mean(axis=1) >= 0.55
                    runs = 0
                    cur_len = 0
                    for val in prof:
                        if val:
                            cur_len += 1
                        else:
                            if cur_len >= min_thick:
                                runs += 1
                            cur_len = 0
                    if cur_len >= min_thick:
                        runs += 1
                    if runs > best_runs:
                        best_runs = runs
                if best_runs in (2, 3):
                    nb = best_runs
    return nb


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


def _build_beam_groups(chord_evs: list[dict], beams: list[dict], d: float) -> list[list[int]]:
    """根据物理符杠框（谁和谁连在同一条符杠下）构建 Union-Find 连符柄分组。"""
    n = len(chord_evs)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for b in beams:
        bx1, bx2 = b["x1"] - 0.55 * d, b["x2"] + 0.55 * d
        by1, by2 = b["y1"] - 0.50 * d, b["y2"] + 0.50 * d
        touched: list[int] = []
        for idx, ev in enumerate(chord_evs):
            s = ev.get("stem")
            if s is None:
                continue
            sx = s["cx"]
            if not (bx1 <= sx <= bx2):
                continue
            mid_s = 0.5 * (s["y1"] + s["y2"])
            if ev.get("stem_dir") == "up":
                tip_lo, tip_hi = s["y1"] - 1.0 * d, mid_s + 0.4 * d
            elif ev.get("stem_dir") == "down":
                tip_lo, tip_hi = mid_s - 0.4 * d, s["y2"] + 1.0 * d
            else:
                tip_lo, tip_hi = s["y1"] - 1.0 * d, s["y2"] + 1.0 * d
            if by2 >= tip_lo and by1 <= tip_hi:
                touched.append(idx)
        for k in range(1, len(touched)):
            _union(touched[0], touched[k])

    groups_map: dict[int, list[int]] = defaultdict(list)
    for idx, ev in enumerate(chord_evs):
        if ev.get("stem") is not None:
            groups_map[_find(idx)].append(idx)

    groups = [sorted(idxs) for idxs in groups_map.values() if len(idxs) >= 2]
    for gid, idxs in enumerate(groups):
        for idx in idxs:
            chord_evs[idx]["beam_group_id"] = gid
    return groups


def _count_dots_for_event(
    ev_x2: float,
    nh_ys: list[float],
    dots: list[dict],
    d: float,
    used_dots: set[int] | None = None,
    next_ev_x1: float | None = None,
) -> int:
    """严格附点绑定：禁止跨过下一音符头偷附点、禁止重复消费、收紧垂直/水平阈值。"""
    x_cap = (next_ev_x1 - 0.15 * d) if next_ev_x1 is not None else 1e9
    cands: list[tuple[float, int]] = []
    for idx, dt in enumerate(dots):
        if used_dots is not None and idx in used_dots:
            continue
        cx = dt["cx"]
        if cx >= x_cap:
            continue
        dx = cx - ev_x2
        if dx < 0.10 * d or dx > 2.1 * d:
            continue
        if any(abs(dt["cy"] - ny) <= 0.55 * d for ny in nh_ys):
            cands.append((cx, idx))
    if not cands:
        return 0
    cands.sort(key=lambda t: t[0])
    # 第 1 个附点必须在 ev_x2 右侧 0.10*d..1.35*d 内
    if cands[0][0] - ev_x2 > 1.35 * d:
        return 0
    dot1_x = cands[0][0]
    matched_idxs = [cands[0][1]]
    cols = [dot1_x]
    # 同一列(和弦多音附点)全部标记已用，仅在距离 dot1 0.35*d..1.05*d 时认作第 2 个复附点
    for cx, idx in cands[1:]:
        if cx - cols[-1] <= 0.35 * d:
            matched_idxs.append(idx)
        elif len(cols) == 1 and 0.35 * d < cx - dot1_x <= 1.05 * d:
            cols.append(cx)
            matched_idxs.append(idx)
    if used_dots is not None:
        used_dots.update(matched_idxs)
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


def _accidental_anchor_y(a: dict) -> float:
    """Return the true pitch-row vertical anchor of an accidental bbox.

    Empirically measured on dataset_v3 GT (1,543 samples, IQR=0.000):
    - flat / double-flat have a tall ascender stem, so their bbox center sits
      ~0.574*d above the notehead (>1 diatonic step); the true belly row lies
      at y1 + 0.728 * (y2 - y1).
    - sharp / natural / double-sharp are vertically centered at cy.
    """
    h = float(a["y2"]) - float(a["y1"])
    if "Flat" in a["cls"] and h > 0:
        return float(a["y1"]) + 0.728 * h
    return float(a["cy"])


def _dedup_accidentals(accids: list[dict], d: float) -> list[dict]:
    """Cross-class NMS for duplicate accidental boxes using anchor y."""
    if len(accids) <= 1:
        return list(accids)
    ordered = sorted(accids, key=lambda a: float(a.get("conf", 1.0)), reverse=True)
    kept: list[dict] = []
    kept_ay: list[float] = []
    for a in ordered:
        ay = _accidental_anchor_y(a)
        ax = float(a["cx"])
        if any(abs(ax - float(k["cx"])) <= 0.45 * d and abs(ay - ky) <= 0.45 * d for k, ky in zip(kept, kept_ay)):
            continue
        kept.append(a)
        kept_ay.append(ay)
    kept.sort(key=lambda a: float(a["cx"]))
    return kept


def _assign_chord_accidentals(
    hs: list[dict],
    accids: list[dict],
    used_accids: set[int],
    d: float,
    prev_ev_x2: float | None = None,
) -> list[float | None]:
    """Optimal 1-to-1 row-correspondence accidental assignment for a chord or beat slice."""
    n = len(hs)
    if n == 0 or not accids:
        return [None] * n

    x1_min = min(float(h["x1"]) for h in hs)
    max_cx = max(float(h["cx"]) for h in hs)
    min_y = min(float(h["cy"]) for h in hs)
    max_y = max(float(h["cy"]) for h in hs)
    dx_max = min(7.8 * d, max(3.4 * d, 1.4 * d + 1.45 * d * n))

    cands: list[tuple[int, dict, float]] = []
    for idx, a in enumerate(accids):
        if idx in used_accids:
            continue
        ax = float(a["cx"])
        if ax >= max_cx - 0.15 * d:
            continue
        if x1_min - ax > dx_max:
            continue
        if prev_ev_x2 is not None and ax <= prev_ev_x2 - 0.35 * d:
            continue
        ay = _accidental_anchor_y(a)
        if ay < min_y - 0.50 * d or ay > max_y + 0.50 * d:
            continue
        cands.append((idx, a, ay))

    if not cands:
        return [None] * n

    from scipy.optimize import linear_sum_assignment

    m = len(cands)
    unmatched = 1e5
    forbidden = 1e9
    cost = np.full((n, m + n), forbidden, dtype=np.float64)
    cost[:, m:] = unmatched

    for ni, h in enumerate(hs):
        hx = float(h["cx"])
        hy = float(h["cy"])
        for ci, (_idx, a, ay) in enumerate(cands):
            ax = float(a["cx"])
            if ax >= hx - 0.15 * d:
                continue
            dy = abs(ay - hy)
            if dy > 0.42 * d:
                continue
            dx_col = max(0.0, x1_min - ax)
            cost[ni, ci] = (dy / d) * 100.0 + (dx_col / d) * 1.0 - 0.5 * float(a.get("conf", 1.0))

    row_ind, col_ind = linear_sum_assignment(cost)
    result: list[float | None] = [None] * n
    for r, c in zip(row_ind, col_ind):
        if c < m and cost[r, c] < unmatched * 0.5:
            idx, a, _ay = cands[c]
            used_accids.add(idx)
            result[r] = ACCID_ALTER.get(a["cls"])
    return result


def _find_accidental_for_nh(
    nh: dict,
    accids: list[dict],
    used_accids: set[int],
    d: float,
    prev_ev_x2: float | None = None,
) -> float | None:
    """在单个音符(如倚音)左侧寻找严格同行/同间升降号(使用降号腹部锚点与左侧屏障)。"""
    best_i = None
    best_score = 1e9
    nh_x = float(nh["cx"])
    nh_y = float(nh["cy"])
    for i, a in enumerate(accids):
        if i in used_accids:
            continue
        ax = float(a["cx"])
        if prev_ev_x2 is not None and ax <= prev_ev_x2 - 0.35 * d:
            continue
        dx = nh_x - ax
        ay = _accidental_anchor_y(a)
        dy = abs(nh_y - ay)
        if 0.15 * d <= dx <= 3.6 * d and dy <= 0.42 * d:
            sc = (dy / d) * 100.0 + (dx / d)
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
    # 检测是否存在真实的垂直双行休止符（如巴赫 M01 左手同拍双行四分休止符，|dy| >= 2.2*d）
    rest_evs = [e for e in evs if e.get("kind") == "rest" and "cy" in e]
    has_dual_row_rests = any(
        abs(rest_evs[i]["x"] - rest_evs[j]["x"]) <= 1.0 * d
        and abs(rest_evs[i]["cy"] - rest_evs[j]["cy"]) >= 2.2 * d
        for i in range(len(rest_evs))
        for j in range(i + 1, len(rest_evs))
    )
    if ((has_opp_overlap and ups and downs) or has_dual_row_rests) and staff_mid_y is not None:
        v1, v2 = [], []
        for e in evs:
            if e["stem_dir"] == "up":
                v1.append(e)
            elif e["stem_dir"] == "down":
                v2.append(e)
            elif e["kind"] == "rest" and "cy" in e:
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


def _dedup_rests(rests: list[dict], chord_evs: list[dict], d: float) -> list[dict]:
    """跨类休止符空间去重，同时保留真实的双行垂直堆叠休止符（|dy| >= 2.2*d）。"""
    if not rests:
        return []
    ordered = sorted(rests, key=lambda r: float(r.get("conf", 1.0)), reverse=True)
    # 1. 跨类/同位置重复框去重 (如 M01 右手 rest32nd+rest8th 距 1.20*d; 左手 y=519/542 距 1.06*d)
    kept: list[dict] = []
    for r in ordered:
        if any(abs(r["cx"] - k["cx"]) <= 0.85 * d and abs(r["cy"] - k["cy"]) <= 1.65 * d for k in kept):
            continue
        kept.append(r)
    # 2. 同一 x 仅在垂直间距 < 2.2*d 时去重；>= 2.2*d 视作真实双行多声部休止符保留！
    ups = [e for e in chord_evs if e.get("stem_dir") == "up"]
    downs = [e for e in chord_evs if e.get("stem_dir") == "down"]
    has_opp_voices = any(abs(u["x"] - dw["x"]) <= 1.2 * d for u in ups for dw in downs)
    if not has_opp_voices and len(kept) > 1:
        x_kept: list[dict] = []
        for r in kept:
            if any(abs(r["cx"] - k["cx"]) <= 0.85 * d and abs(r["cy"] - k["cy"]) < 2.2 * d for k in x_kept):
                continue
            x_kept.append(r)
        kept = x_kept
    return kept


def _align_measure_voices_by_x(voices_by_staff: list[list[list[dict]]], d: float, meas_beats: float):
    """跨谱表 + 跨声部 x 坐标拍位同步（含小节头锚定与漏检前导休止恢复）。

    返回每个 (staff_idx, voice_idx, event_idx) 的精确 beat offset (Fraction)。
    """
    meas_ql = _safe_ql(meas_beats)
    offsets: dict[tuple[int, int, int], Fraction] = {}
    all_evs = []
    for si, voices in enumerate(voices_by_staff):
        for vi, vevs in enumerate(voices):
            # 整小节休止符在制谱中水平居中，绝不能参与跨谱表 x 列拍位吸附（否则会被拉到拍 2.0 劈成两个二分休止！）
            if (
                len(vevs) == 1
                and vevs[0].get("kind") == "rest"
                and (vevs[0].get("is_whole_rest") or _safe_ql(vevs[0]["dur"]) >= meas_ql)
            ):
                offsets[(si, vi, 0)] = Fraction(0, 1)
                continue
            for ei, ev in enumerate(vevs):
                all_evs.append((ev["x"], si, vi, ei, _safe_ql(ev["dur"]), float(ev.get("rhythm_conf", 0.85))))
    if not all_evs:
        return offsets

    all_evs.sort(key=lambda t: t[0])
    # 按 x 聚类为垂直同步列 (tolerance = 0.68 * d，锁定左右手同时弹奏的音符)
    cols: list[list[tuple]] = [[all_evs[0]]]
    for item in all_evs[1:]:
        if item[0] - cols[-1][0][0] <= 0.68 * d:
            cols[-1].append(item)
        else:
            cols.append([item])

    cursor: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
    for col_idx, col in enumerate(cols):
        if col_idx == 0:
            # 小节头锚定：首列所有声部首事件强制对齐 0.0 拍
            for _x, si, vi, ei, dur, _rc in col:
                off = Fraction(0, 1) if ei == 0 else cursor[(si, vi)]
                offsets[(si, vi, ei)] = off
                cursor[(si, vi)] = off + dur
            continue

        col_cursors = [cursor[(si, vi)] for _x, si, vi, _ei, _dur, _rc in col]
        c_min, c_max = min(col_cursors), max(col_cursors)
        normal_sync = (
            len(col) >= 2
            and c_max > c_min
            and (c_max - c_min) <= Fraction(1, 1)
            and c_max < meas_ql
        )
        # 置信度加权同步：优先向高置信度声部的拍位游标对齐（同置信度取 c_max）
        shared_off = None
        if normal_sync:
            best_item = max(col, key=lambda t: (round(t[5], 2), cursor[(t[1], t[2])]))
            cand_off = cursor[(best_item[1], best_item[2])]
            if cand_off < meas_ql:
                shared_off = cand_off
        for _x, si, vi, ei, dur, _rc in col:
            cur_off = cursor[(si, vi)]
            if shared_off is not None:
                off = shared_off
            elif (
                len(col) >= 2
                and ei == 0
                and cur_off == 0
                and Fraction(0, 1) < c_max <= Fraction(2, 1)
                and c_max < meas_ql
            ):
                # 漏检前导休止恢复：另一谱表同列已推进到 c_max，本声部首事件同列对齐到 c_max
                off = c_max
            else:
                off = cur_off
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
        if float(ql) < 4.0 and ev.get("stem_dir") in ("up", "down"):
            obj.stemDirection = ev["stem_dir"]
    if ev.get("tie_start"):
        obj.tie = m21tie.Tie("start")
    for acls in ev.get("artics", ()):
        if "Staccato" in acls:
            obj.articulations.append(m21art.Staccato())
        elif "Marcato" in acls:
            obj.articulations.append(m21art.StrongAccent())
        elif "Accent" in acls:
            obj.articulations.append(m21art.Accent())
        elif "Tenuto" in acls:
            obj.articulations.append(m21art.Tenuto())
        elif "fermata" in acls.lower():
            f_obj = m21expr.Fermata()
            f_obj.type = "inverted" if "Below" in acls else "upright"
            obj.expressions.append(f_obj)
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


def _dedup_boxes_x(boxes: list[dict], min_dx: float) -> list[dict]:
    """按中心 x 排序并去重横向间距小于 min_dx 的重叠框（保留高置信）。"""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda x: float(x["cx"]))
    out: list[dict] = []
    for x in ordered:
        if out and float(x["cx"]) - float(out[-1]["cx"]) < min_dx:
            if float(x.get("conf", 1.0)) > float(out[-1].get("conf", 1.0)):
                out[-1] = x
        else:
            out.append(x)
    return out


def _detect_key_signature_change(
    staff_dets_list: list[dict],
    st: dict,
    x_start: float,
    x_end: float,
    prev_ks: int,
    *,
    is_system_start: bool = False,
) -> tuple[int | None, int | None, set[int]]:
    """通用调号/临时还原转调解析器（支持先还原再加新升降号、转 C 调、误检 accidentalNatural 兜底）。

    返回 `(new_ks, cancel_fifths, consumed_ids)`：
    - `new_ks`: 检测到的新五度圈调号 `[-7, +7]`；未检测到调号变化区域则返回 `None`。
    - `cancel_fifths`: 若视觉上出现取消还原记号且确实从 `prev_ks != 0` 转调，则记录 `prev_ks` 供 MusicXML 写出 `<cancel>`。
    - `consumed_ids`: 被归入调号区的检测框 `id(det)` 集合，防止 Beat 1 和弦误抢占还原记号。
    """
    d = max(4.0, float(st["d_staff"]))
    y_lo = float(st["y_top"]) - 1.2 * d
    y_hi = float(st["y_bottom"]) + 1.2 * d

    in_band = [
        x for x in staff_dets_list
        if x_start <= float(x["cx"]) < x_end and y_lo <= float(x["cy"]) <= y_hi
    ]
    all_key_boxes = [
        x for x in in_band
        if x.get("cls") in ("keySharp", "keyFlat", "keyNatural") and float(x.get("conf", 1.0)) >= 0.30
    ]
    high_key_boxes = [x for x in all_key_boxes if float(x.get("conf", 1.0)) >= 0.55]
    ts_boxes = [x for x in in_band if str(x.get("cls", "")).startswith("timeSig")]

    # 计算真实首个音符/休止 x1，过滤重叠在高置信 key* 或 timeSig* 上的低置信假音符头
    ev_x1s: list[float] = []
    for x in in_band:
        cls = str(x.get("cls", ""))
        conf = float(x.get("conf", 1.0))
        if cls.startswith("rest") and conf >= 0.45:
            ev_x1s.append(float(x["x1"]))
        elif cls.startswith("notehead"):
            if conf < 0.65 and any(
                abs(float(x["cx"]) - float(kb["cx"])) <= 0.60 * d
                and abs(float(x["cy"]) - float(kb["cy"])) <= 1.0 * d
                for kb in high_key_boxes
            ):
                continue
            if "Whole" in cls and any(
                abs(float(x["cx"]) - float(tb["cx"])) <= 1.2 * d
                and abs(float(x["cy"]) - float(tb["cy"])) <= 1.6 * d
                for tb in ts_boxes
            ):
                continue
            ev_x1s.append(float(x["x1"]))
    true_ev_x1 = min(ev_x1s) if ev_x1s else None

    max_span = 18.0 * d if is_system_start else 14.0 * d
    ks_lim = min(x_end, x_start + max_span)
    if true_ev_x1 is not None and (not is_system_start or true_ev_x1 > x_start + 3.0 * d):
        ks_lim = min(ks_lim, true_ev_x1 + 0.15 * d)

    # 锚点：小节左线或小节开头谱号右缘
    anchor_x = x_start
    open_clefs = [
        x for x in in_band
        if x.get("cls") in PITCH_CLEFS
        and float(x.get("conf", 1.0)) >= 0.35
        and float(x["cx"]) < min(ks_lim, x_start + 4.5 * d)
    ]
    if open_clefs:
        anchor_x = max(anchor_x, max(float(c["x2"]) for c in open_clefs))

    explicit_keys = sorted(
        [x for x in all_key_boxes if float(x["cx"]) < ks_lim],
        key=lambda x: float(x["cx"]),
    )
    if not is_system_start and explicit_keys:
        eff_anchor = anchor_x
        pre_nats = _dedup_boxes_x(
            [
                x for x in in_band
                if x.get("cls") == "accidentalNatural"
                and float(x.get("conf", 1.0)) >= 0.40
                and anchor_x - 0.3 * d <= float(x["cx"]) < float(explicit_keys[0]["cx"])
            ],
            0.4 * d,
        )
        for an in pre_nats:
            if float(an["cx"]) <= eff_anchor + 3.8 * d:
                eff_anchor = max(eff_anchor, float(an["x2"]))
            else:
                break
        if float(explicit_keys[0]["cx"]) > eff_anchor + 3.8 * d:
            explicit_keys = []
        else:
            chain = [explicit_keys[0]]
            for kb in explicit_keys[1:]:
                if float(kb["cx"]) - float(chain[-1]["cx"]) <= 3.5 * d:
                    chain.append(kb)
                else:
                    break
            explicit_keys = chain

    ks_sf = [x for x in explicit_keys if x.get("cls") in ("keySharp", "keyFlat")]
    ks_nat_explicit = _dedup_boxes_x(
        [
            x for x in explicit_keys
            if x.get("cls") == "keyNatural" and float(x.get("conf", 1.0)) >= 0.35
        ],
        0.4 * d,
    )

    # accidentalNatural 严格防误判兜底（防止 YOLO 把调号取消还原号误分到普通临时还原号）
    acc_nat_cands = [
        x for x in in_band
        if x.get("cls") == "accidentalNatural"
        and float(x.get("conf", 1.0)) >= 0.40
        and float(x["cx"]) < ks_lim
        and not any(abs(float(x["cx"]) - float(kn["cx"])) < 0.4 * d for kn in ks_nat_explicit)
    ]
    proven_acc_nats: list[dict] = []
    if explicit_keys and acc_nat_cands:
        # B1: 与显式 key* 同簇且位于最右显式 key* 左侧 4.5*d 链内
        rightmost_key_x = max(float(k["cx"]) for k in explicit_keys)
        cluster_xs = sorted(float(k["cx"]) for k in explicit_keys)
        for an in sorted(acc_nat_cands, key=lambda z: -float(z["cx"])):
            ax = float(an["cx"])
            if ax < rightmost_key_x and any(0.0 < cx_k - ax <= 4.5 * d for cx_k in cluster_xs):
                proven_acc_nats.append(an)
                cluster_xs.append(ax)
    elif not ks_sf and not ks_nat_explicit and abs(int(prev_ks)) >= 2 and len(acc_nat_cands) >= 2:
        # B2: 无任何显式 key* 时，仅当多个连续还原号成列且明显早于 Beat 1（或与拍号分隔）才判转 C 调
        ded_an = _dedup_boxes_x(acc_nat_cands, 0.4 * d)
        if len(ded_an) >= 2 and float(ded_an[0]["cx"]) <= anchor_x + 4.5 * d:
            chain = [ded_an[0]]
            for an in ded_an[1:]:
                dx = float(an["cx"]) - float(chain[-1]["cx"])
                if 0.45 * d <= dx <= 2.2 * d:
                    chain.append(an)
                else:
                    break
            if len(chain) >= 2:
                chain_x2 = max(float(a["x2"]) for a in chain)
                has_ts_sep = (
                    true_ev_x1 is not None
                    and any(float(chain[-1]["cx"]) < float(tb["cx"]) < true_ev_x1 for tb in ts_boxes)
                )
                if true_ev_x1 is None or chain_x2 < true_ev_x1 - 1.1 * d or has_ts_sep:
                    proven_acc_nats = chain

    ks_nat = _dedup_boxes_x(ks_nat_explicit + proven_acc_nats, 0.4 * d)
    consumed = {id(x) for x in ks_sf} | {id(x) for x in ks_nat}
    if ks_sf:
        new_ks = _parse_key_signature_valid(ks_sf, st)
        cancel_fifths = int(prev_ks) if (ks_nat and int(prev_ks) != 0 and new_ks != int(prev_ks)) else None
        return new_ks, cancel_fifths, consumed
    if ks_nat:
        cancel_fifths = int(prev_ks) if int(prev_ks) != 0 else None
        return 0, cancel_fifths, consumed
    return None, None, set()


def _detect_trailing_cautionary_key_change(
    staff_dets_list: list[dict],
    st: dict,
    mx1: float,
    mx2: float,
    prev_ks: int,
) -> tuple[int | None, int | None]:
    """检测行末最后一小节右缘的预告性调号切换（含取消还原号）。"""
    d = max(4.0, float(st["d_staff"]))
    y_lo = float(st["y_top"]) - 1.2 * d
    y_hi = float(st["y_bottom"]) + 1.2 * d
    in_bar = [
        x for x in staff_dets_list
        if mx1 <= float(x["cx"]) < mx2 and y_lo <= float(x["cy"]) <= y_hi
    ]
    ev_x2s = [
        float(x["x2"]) for x in in_bar
        if (str(x.get("cls", "")).startswith("notehead") and float(x.get("conf", 1.0)) >= 0.45)
        or (str(x.get("cls", "")).startswith("rest") and float(x.get("conf", 1.0)) >= 0.45)
    ]
    if not ev_x2s:
        return None, None
    last_ev_x2 = max(ev_x2s)
    if mx2 - last_ev_x2 < 1.0 * d:
        return None, None

    caut_keys = [
        x for x in staff_dets_list
        if x.get("cls") in ("keySharp", "keyFlat", "keyNatural")
        and float(x.get("conf", 1.0)) >= 0.40
        and y_lo <= float(x["cy"]) <= y_hi
        and (last_ev_x2 + 0.5 * d) < float(x["cx"]) <= (mx2 + 0.4 * d)
    ]
    if not caut_keys:
        return None, None
    ks_sf = [x for x in caut_keys if x.get("cls") in ("keySharp", "keyFlat")]
    ks_nat = _dedup_boxes_x([x for x in caut_keys if x.get("cls") == "keyNatural"], 0.4 * d)
    if ks_sf:
        new_ks = _parse_key_signature_valid(ks_sf, st)
        cancel_fifths = int(prev_ks) if (ks_nat and int(prev_ks) != 0 and new_ks != int(prev_ks)) else None
        return new_ks, cancel_fifths
    if ks_nat and int(prev_ks) != 0:
        return 0, int(prev_ks)
    return None, None


def _dedup_noteheads_cross_class(nh_list: list[dict], d: float) -> list[dict]:
    """跨类音符头 NMS：消除同一物理位置上 OnLine+InSpace / Half+Black 等双检叠音。"""
    if len(nh_list) <= 1:
        return nh_list
    ordered = sorted(nh_list, key=lambda x: float(x.get("conf", 1.0)), reverse=True)
    kept: list[dict] = []
    for nh in ordered:
        if any(abs(nh["cx"] - k["cx"]) <= 0.48 * d and abs(nh["cy"] - k["cy"]) <= 0.48 * d for k in kept):
            continue
        kept.append(nh)
    return kept


def _tie_pair_objects(o1, o2, shared: set[int], placement: str | None = None) -> None:
    """在两个共享相同 MIDI 音高的 music21 Note/Chord 之间安全建立延音线（支持双音和弦单侧/双侧方向）。"""
    valid_p = placement if placement in ("above", "below") else None
    if len(shared) == 2 and valid_p is not None and (isinstance(o1, m21chord.Chord) or isinstance(o2, m21chord.Chord)):
        target_shared = {max(shared)} if valid_p == "above" else {min(shared)}
    else:
        target_shared = shared

    def _mk_start(existing):
        t_obj = m21tie.Tie("continue" if existing is not None else "start")
        if valid_p is not None:
            t_obj.placement = valid_p
        return t_obj

    if isinstance(o1, m21note.Note) and isinstance(o2, m21note.Note):
        o1.tie = _mk_start(o1.tie)
        o2.tie = m21tie.Tie("stop")
    else:
        if isinstance(o1, m21chord.Chord):
            for n_sub in o1.notes:
                if n_sub.pitch.midi in target_shared:
                    n_sub.tie = _mk_start(n_sub.tie)
        elif o1.pitch.midi in target_shared:
            o1.tie = _mk_start(o1.tie)
        if isinstance(o2, m21chord.Chord):
            for n_sub in o2.notes:
                if n_sub.pitch.midi in target_shared:
                    n_sub.tie = m21tie.Tie("stop")
        elif o2.pitch.midi in target_shared:
            o2.tie = m21tie.Tie("stop")


def _optimize_voice_rhythm_dp(vevs: list[dict], meas_beats: float, max_cost: float = 2.6) -> list[dict]:
    """置信度加权二进拍网 DP（k/2^n）+ n 连音首尾端点宏块插值。

    - 普通音符/休止强制落在 32 分二进拍网 (k / 8 拍) 上；
    - 同一 n 连音组打包为单个二进宏块，首尾定在 k/8 后组内均分 Fraction(u, 8*n)；
    - 代价按 rhythm_conf 加权：优先修正低置信度可疑区域，严守高置信度音符。
    """
    if len(vevs) < 2 or meas_beats <= 0:
        return vevs
    raw_sum = sum(float(e.get("dur", 0.0)) for e in vevs)
    if abs(raw_sum - meas_beats) <= 0.04:
        return vevs
    if not (0.45 * meas_beats <= raw_sum <= 1.75 * meas_beats):
        return vevs
    target = int(round(meas_beats * 8.0))
    if target <= 0 or target > 128:
        return vevs

    # 将连续同 tuplet_group 的事件合并为宏块
    blocks: list[list[int]] = []
    i = 0
    while i < len(vevs):
        tg = vevs[i].get("tuplet_group")
        if tg is not None:
            j = i + 1
            while j < len(vevs) and vevs[j].get("tuplet_group") == tg:
                j += 1
            blocks.append(list(range(i, j)))
            i = j
        else:
            blocks.append([i])
            i += 1

    cand_lists: list[list[tuple[int, float]]] = []
    for blk in blocks:
        rconf = min(float(vevs[idx].get("rhythm_conf", 0.85)) for idx in blk)
        w_conf = 0.45 + 1.15 * max(0.25, min(1.0, rconf))
        if len(blk) >= 2 and vevs[blk[0]].get("tuplet_group") is not None:
            span0 = sum(float(vevs[idx].get("dur", 0.0)) for idx in blk)
            u0 = max(1, int(round(span0 * 8.0)))
            cands: dict[int, float] = {u0: 0.0}
            cands.setdefault(u0 * 2, 1.5 * w_conf)
            if u0 >= 2 and u0 % 2 == 0:
                cands.setdefault(u0 // 2, 1.5 * w_conf)
        else:
            ev = vevs[blk[0]]
            u0 = max(1, int(round(float(ev.get("dur", 0.25)) * 8.0)))
            cands = {u0: 0.0}
            kind = ev.get("kind")
            if kind == "chord":
                hs = ev.get("noteheads") or []
                fcls = hs[0]["cls"] if hs else ""
                if "Half" not in fcls and "Whole" not in fcls and "DoubleWhole" not in fcls:
                    if u0 % 2 == 0:
                        cands.setdefault(int(u0 * 3 // 2), 1.0 * w_conf)
                    if u0 % 3 == 0 and u0 // 3 >= 1:
                        cands.setdefault(int((u0 * 2) // 3), 1.0 * w_conf)
                    cands.setdefault(u0 * 2, 1.5 * w_conf)
                    if u0 >= 2 and u0 % 2 == 0:
                        cands.setdefault(u0 // 2, 1.5 * w_conf)
            elif kind == "rest" and not ev.get("is_whole_rest"):
                if u0 % 2 == 0:
                    cands.setdefault(int(u0 * 3 // 2), 0.9 * w_conf)
                if u0 % 3 == 0 and u0 // 3 >= 1:
                    cands.setdefault(int((u0 * 2) // 3), 0.9 * w_conf)
                cands.setdefault(u0 * 2, 1.3 * w_conf)
                if u0 >= 2 and u0 % 2 == 0:
                    cands.setdefault(u0 // 2, 1.3 * w_conf)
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

    chosen_u = [0] * len(blocks)
    s = target
    for bi in range(len(blocks), 0, -1):
        _c, sp, u = layers[bi][s]
        chosen_u[bi - 1] = u
        s = sp

    out = [dict(ev) for ev in vevs]
    for bi, blk in enumerate(blocks):
        u = chosen_u[bi]
        if len(blk) >= 2 and vevs[blk[0]].get("tuplet_group") is not None:
            per = float(Fraction(u, 8 * len(blk)))
            for idx in blk:
                out[idx]["dur"] = per
        else:
            out[blk[0]]["dur"] = u / 8.0
    return out


# ---------------------------------------------------------------------------
# 6. 物理证据驱动的谱表/系统归属 + 主重建函数
# ---------------------------------------------------------------------------


def _ledger_chain_evidence(
    dark: np.ndarray | None,
    h: dict,
    st: dict,
    side: str,
) -> tuple[bool, int, int, float]:
    """Check dark pixel coverage along consecutive ledger lines from staff `st` toward notehead `h`.

    Empirically validated on 612 real gap notes in dataset_v3:
    - True owning staff: mean=0.999, p10=1.00, median=1.00
    - False neighbor staff: mean=0.236, median=0.23, p90=0.40

    Returns: (has_chain, consec_hits, n_led, grid_err).
    """
    d = max(1.0, float(st["d_staff"]))
    if side == "below":
        steps = (float(h["cy"]) - float(st["y_bottom"])) / d
    else:
        steps = (float(st["y_top"]) - float(h["cy"])) / d
    grid_err = abs(steps * 2.0 - round(steps * 2.0))
    if dark is None or dark.size == 0 or steps < 0.75:
        return (False, 0, 0, grid_err)
    n_led = int(math.floor(steps + 0.25))
    if n_led <= 0 or n_led > 8:
        return (False, 0, 0, grid_err)

    H, W = dark.shape
    band = max(1, int(round(0.22 * d)))
    hits: list[bool] = []
    for k in range(1, n_led + 1):
        yk = float(st["y_bottom"]) + k * d if side == "below" else float(st["y_top"]) - k * d
        yi1 = max(0, int(round(yk)) - band)
        yi2 = min(H, int(round(yk)) + band + 1)
        if yi2 <= yi1:
            hits.append(False)
            continue
        if k < n_led or abs(steps - k) > 0.30:
            x1 = max(0, int(round(float(h["x1"]) - 0.25 * d)))
            x2 = min(W, int(round(float(h["x2"]) + 0.25 * d)))
            cov = float(dark[yi1:yi2, x1:x2].mean(axis=1).max()) if x2 > x1 else 0.0
        else:
            lx1 = max(0, int(round(float(h["x1"]) - 0.38 * d)))
            lx2 = min(W, int(round(float(h["x1"]) + 0.05 * d)))
            rx1 = max(0, int(round(float(h["x2"]) - 0.05 * d)))
            rx2 = min(W, int(round(float(h["x2"]) + 0.38 * d)))
            lcov = float(dark[yi1:yi2, lx1:lx2].mean(axis=1).max()) if lx2 > lx1 else 0.0
            rcov = float(dark[yi1:yi2, rx1:rx2].mean(axis=1).max()) if rx2 > rx1 else 0.0
            cov = max(lcov, rcov)
        hits.append(cov >= 0.45)

    consec_hits = 0
    for ok in hits:
        if ok:
            consec_hits += 1
        else:
            break
    total_hits = sum(1 for ok in hits if ok)
    has_chain = (consec_hits == n_led) or (n_led >= 3 and hits[0] and total_hits >= n_led - 1)
    return (has_chain, consec_hits, n_led, grid_err)


def _assign_symbols_to_staves(
    systems: list[list[dict]],
    sym_pool: list[dict],
    dark: np.ndarray | None,
):
    """Assign every symbol to at most ONE owning (sys_idx, local_si) via physical evidence.

    Replaces the old hard ±3.5*d system clip and naive midpoint/nearest-staff split,
    handling extreme ledger lines (>3.5*d), tight inter-system gaps (<7*d), and
    gap notes crossing past the vertical midpoint between adjacent staves.
    """
    n_sys = len(systems)
    staff_dets_by_sys: list[list[list[dict]]] = [[[] for _ in sst] for sst in systems]
    sys_stems_by_sys: list[list[dict]] = [[] for _ in range(n_sys)]
    sys_beams_by_sys: list[list[dict]] = [[] for _ in range(n_sys)]
    sys_flags_by_sys: list[list[dict]] = [[] for _ in range(n_sys)]
    sys_expr_by_sys: list[list[dict]] = [[] for _ in range(n_sys)]

    flat: list[tuple[int, int, dict]] = []
    for sys_idx, sst in enumerate(systems):
        for local_si, st in enumerate(sst):
            flat.append((sys_idx, local_si, st))
    flat.sort(key=lambda t: (float(t[2]["y_top"]), float(t[2]["x1"])))
    if not flat:
        return staff_dets_by_sys, sys_stems_by_sys, sys_beams_by_sys, sys_flags_by_sys, sys_expr_by_sys

    # Static non-overlapping midpoint bounds for fallback system lookup & expressions
    sys_mid_bounds: list[tuple[float, float]] = []
    sys_d_meds: list[float] = []
    for si_b, sst in enumerate(systems):
        sd_b = float(np.median([s["d_staff"] for s in sst]))
        sy1_b = min(float(s["y_top"]) for s in sst)
        sy2_b = max(float(s["y_bottom"]) for s in sst)
        lo_y = sy1_b - 7.5 * sd_b
        hi_y = sy2_b + 7.5 * sd_b
        if si_b > 0:
            prev_bot = max(float(s["y_bottom"]) for s in systems[si_b - 1])
            lo_y = max(lo_y, 0.5 * (prev_bot + sy1_b))
        if si_b + 1 < n_sys:
            nxt_top = min(float(s["y_top"]) for s in systems[si_b + 1])
            hi_y = min(hi_y, 0.5 * (sy2_b + nxt_top))
        sys_mid_bounds.append((lo_y, hi_y))
        sys_d_meds.append(sd_b)

    def _sys_by_y(cy: float) -> int | None:
        for si_b, (lo_y, hi_y) in enumerate(sys_mid_bounds):
            if lo_y <= cy <= hi_y:
                return si_b
        return None

    def _nearest_flat_staff(y_val: float, max_d_mult: float = 7.5) -> tuple[int, int] | None:
        best_fi = None
        best_norm_dist = 1e9
        for fi, (_sidx, _lsi, st) in enumerate(flat):
            sd = max(1.0, float(st["d_staff"]))
            if float(st["y_top"]) <= y_val <= float(st["y_bottom"]):
                dist = 0.0
            else:
                dist = min(abs(y_val - float(st["y_top"])), abs(y_val - float(st["y_bottom"])))
            if dist <= max_d_mult * sd:
                nd = dist / sd
                if nd < best_norm_dist:
                    best_norm_dist = nd
                    best_fi = fi
        if best_fi is None:
            return None
        return (flat[best_fi][0], flat[best_fi][1])

    def _stem_touches_nh(s: dict, h: dict, d: float) -> bool:
        dx = min(
            abs(float(s["cx"]) - float(h["x1"])),
            abs(float(s["cx"]) - float(h["x2"])),
            abs(float(s["cx"]) - float(h["cx"])),
        )
        if dx > 0.62 * d:
            return False
        return (float(s["y1"]) - 1.2 * d) <= float(h["cy"]) <= (float(s["y2"]) + 1.2 * d)

    all_nhs: list[dict] = []
    all_stems: list[dict] = []
    all_beams: list[dict] = []
    all_flags: list[dict] = []
    all_exprs: list[dict] = []
    all_others: list[dict] = []
    for x in sym_pool:
        cls = x["cls"]
        if cls.startswith("notehead"):
            all_nhs.append(x)
        elif cls == "stem":
            all_stems.append(x)
        elif cls == "beam":
            all_beams.append(x)
        elif cls.startswith("flag"):
            all_flags.append(x)
        elif cls.startswith("dynamic") or cls in ("slur", "tie", "keyboardPedalPed", "keyboardPedalUp", "repeatDot"):
            all_exprs.append(x)
        else:
            all_others.append(x)

    # Step A: interior anchor noteheads (strictly inside a staff ±0.65*d)
    nh_flat: dict[int, int] = {}
    interior_nhs_by_stem: dict[int, set[int]] = defaultdict(set)
    for h in all_nhs:
        hy = float(h["cy"])
        in_cands: list[tuple[float, int]] = []
        for fi, (_sidx, _lsi, st) in enumerate(flat):
            sd = max(1.0, float(st["d_staff"]))
            if float(st["y_top"]) - 0.65 * sd <= hy <= float(st["y_bottom"]) + 0.65 * sd:
                mid = 0.5 * (float(st["y_top"]) + float(st["y_bottom"]))
                in_cands.append((abs(hy - mid), fi))
        if in_cands:
            in_cands.sort()
            nh_flat[id(h)] = in_cands[0][1]

    # Pre-index interior noteheads touching each stem for Step B
    interior_nhs = [h for h in all_nhs if id(h) in nh_flat]
    for s_idx_i, s in enumerate(all_stems):
        for h in interior_nhs:
            fi = nh_flat[id(h)]
            sd = max(1.0, float(flat[fi][2]["d_staff"]))
            if _stem_touches_nh(s, h, sd):
                interior_nhs_by_stem[s_idx_i].add(fi)

    # Step B: resolve gap & outer-boundary noteheads using physical evidence
    for h in all_nhs:
        if id(h) in nh_flat:
            continue
        hy = float(h["cy"])
        upper_fi = None
        lower_fi = None
        for fi, (_sidx, _lsi, st) in enumerate(flat):
            if float(st["y_bottom"]) < hy:
                upper_fi = fi
            elif float(st["y_top"]) > hy and lower_fi is None:
                lower_fi = fi
        if upper_fi is not None:
            u_st = flat[upper_fi][2]
            if hy - float(u_st["y_bottom"]) > 7.5 * max(1.0, float(u_st["d_staff"])):
                upper_fi = None
        if lower_fi is not None:
            l_st = flat[lower_fi][2]
            if float(l_st["y_top"]) - hy > 7.5 * max(1.0, float(l_st["d_staff"])):
                lower_fi = None
        if upper_fi is None and lower_fi is None:
            continue

        if upper_fi is None or lower_fi is None:
            fi = upper_fi if upper_fi is not None else lower_fi
            st = flat[fi][2]
            sd = max(1.0, float(st["d_staff"]))
            side = "below" if fi == upper_fi else "above"
            dist = (hy - float(st["y_bottom"])) if side == "below" else (float(st["y_top"]) - hy)
            if dist <= 3.5 * sd:
                nh_flat[id(h)] = fi
            else:
                has_chain, _con, n_led, _err = _ledger_chain_evidence(dark, h, st, side)
                stem_ok = False
                for s in all_stems:
                    if not _stem_touches_nh(s, h, sd):
                        continue
                    if side == "above" and float(s["y2"]) >= float(st["y_top"]) - 2.0 * sd:
                        stem_ok = True
                        break
                    if side == "below" and float(s["y1"]) <= float(st["y_bottom"]) + 2.0 * sd:
                        stem_ok = True
                        break
                if (has_chain and n_led >= 3) or stem_ok:
                    nh_flat[id(h)] = fi
            continue

        U = flat[upper_fi][2]
        L = flat[lower_fi][2]
        d_u = max(1.0, float(U["d_staff"]))
        d_l = max(1.0, float(L["d_staff"]))
        d = 0.5 * (d_u + d_l)
        du = max(0.0, hy - float(U["y_bottom"]))
        dl = max(0.0, float(L["y_top"]) - hy)

        has_u, _con_u, nu, err_u = _ledger_chain_evidence(dark, h, U, "below")
        has_l, _con_l, nl, err_l = _ledger_chain_evidence(dark, h, L, "above")
        score_u = -(du / d_u) - 1.5 * err_u
        score_l = -(dl / d_l) - 1.5 * err_l

        # Evidence 1: ledger-line ladder
        if has_u and not has_l and nu >= 1:
            score_u += (10.0 if nu >= 2 else 6.0)
        elif has_l and not has_u and nl >= 1:
            score_l += (10.0 if nl >= 2 else 6.0)
        elif has_u and has_l:
            if nu >= 2 and nl == 1:
                score_u += 6.0
            elif nl >= 2 and nu == 1:
                score_l += 6.0

        # Evidence 2: attached stem topology
        for s_idx_i, s in enumerate(all_stems):
            if not _stem_touches_nh(s, h, d):
                continue
            anch_set = interior_nhs_by_stem.get(s_idx_i, set())
            has_anch_u = upper_fi in anch_set
            has_anch_l = lower_fi in anch_set
            if has_anch_u and not has_anch_l:
                score_u += 8.0
            elif has_anch_l and not has_anch_u:
                score_l += 8.0
            if float(s["y1"]) <= float(U["y_bottom"]) + 0.45 * d_u and float(s["y2"]) < float(L["y_top"]) - 0.45 * d_l:
                score_u += 5.0
            if float(s["y2"]) >= float(L["y_top"]) - 0.45 * d_l and float(s["y1"]) > float(U["y_bottom"]) + 0.45 * d_u:
                score_l += 5.0

        nh_flat[id(h)] = upper_fi if score_u >= score_l else lower_fi

    resolved_nhs: list[tuple[dict, int, int, float]] = []
    for h in all_nhs:
        fi = nh_flat.get(id(h))
        if fi is None:
            continue
        sidx, lsi, st = flat[fi]
        staff_dets_by_sys[sidx][lsi].append(h)
        resolved_nhs.append((h, sidx, lsi, max(1.0, float(st["d_staff"]))))

    # Step C: route stems -> beams/flags coherently to owning system
    stem_sys: dict[int, int] = {}
    resolved_stems: list[tuple[dict, int, float]] = []
    for s in all_stems:
        votes: dict[int, int] = defaultdict(int)
        for h, sidx, _lsi, sd in resolved_nhs:
            if _stem_touches_nh(s, h, sd):
                votes[sidx] += 1
        if votes:
            chosen_sys = max(votes.items(), key=lambda kv: kv[1])[0]
        else:
            chosen_sys = _sys_by_y(float(s["cy"]))
        if chosen_sys is not None:
            stem_sys[id(s)] = chosen_sys
            sys_stems_by_sys[chosen_sys].append(s)
            resolved_stems.append((s, chosen_sys, sys_d_meds[chosen_sys]))

    for lst, target in ((all_beams, sys_beams_by_sys), (all_flags, sys_flags_by_sys)):
        for obj in lst:
            ox1, ox2 = float(obj["x1"]), float(obj["x2"])
            oy1, oy2 = float(obj["y1"]), float(obj["y2"])
            votes: dict[int, int] = defaultdict(int)
            for s, sidx, sd in resolved_stems:
                sx = float(s["cx"])
                if ox1 - 0.55 * sd <= sx <= ox2 + 0.55 * sd:
                    sy1, sy2 = float(s["y1"]), float(s["y2"])
                    if oy2 >= sy1 - 1.5 * sd and oy1 <= sy2 + 1.5 * sd:
                        votes[sidx] += 1
            if votes:
                chosen_sys = max(votes.items(), key=lambda kv: kv[1])[0]
            else:
                chosen_sys = _sys_by_y(float(obj["cy"]))
            if chosen_sys is not None:
                target[chosen_sys].append(obj)

    # Step D: route dependent non-notehead symbols to attached notehead's staff
    for x in all_others:
        cls = x["cls"]
        dest: tuple[int, int] | None = None
        if cls in ACCID_ALTER:
            ay = _accidental_anchor_y(x)
            ax = float(x["cx"])
            best_sc = 1e9
            for h, sidx, lsi, sd in resolved_nhs:
                dx = float(h["cx"]) - ax
                dy = abs(ay - float(h["cy"]))
                if 0.12 * sd <= dx <= 6.5 * sd and dy <= 0.45 * sd:
                    sc = (dy / sd) * 100.0 + (dx / sd)
                    if sc < best_sc:
                        best_sc = sc
                        dest = (sidx, lsi)
            if dest is None:
                dest = _nearest_flat_staff(ay, 7.5)
        elif cls == "augmentationDot":
            dx_c = float(x["cx"])
            dy_c = float(x["cy"])
            best_sc = 1e9
            for h, sidx, lsi, sd in resolved_nhs:
                dx = dx_c - float(h["x2"])
                dy = abs(dy_c - float(h["cy"]))
                if 0.05 * sd <= dx <= 2.2 * sd and dy <= 0.55 * sd:
                    sc = (dy / sd) * 20.0 + (dx / sd)
                    if sc < best_sc:
                        best_sc = sc
                        dest = (sidx, lsi)
            if dest is None:
                dest = _nearest_flat_staff(dy_c, 7.5)
        elif cls.startswith(("artic", "fermata")):
            ax = float(x["cx"])
            ay = float(x["cy"])
            best_sc = 1e9
            for h, sidx, lsi, sd in resolved_nhs:
                dx = abs(ax - float(h["cx"]))
                dy = abs(ay - float(h["cy"]))
                if dx <= 0.85 * sd and 0.35 * sd <= dy <= 3.5 * sd:
                    sc = (dy / sd)
                    if sc < best_sc:
                        best_sc = sc
                        dest = (sidx, lsi)
            if dest is None:
                dest = _nearest_flat_staff(ay, 7.5)
        elif cls.startswith("tuplet") or cls == "ottavaBracket":
            dest = _nearest_flat_staff(float(x["cy"]), 7.5)
        else:
            dest = _nearest_flat_staff(float(x["cy"]), 4.2)

        if dest is not None:
            staff_dets_by_sys[dest[0]][dest[1]].append(x)

    # Step E: expressions assigned uniquely per system via non-overlapping midpoint bounds
    # (pedal marks below a bass staff bind preferentially to the system ABOVE!)
    for x in all_exprs:
        cy = float(x["cy"])
        chosen_sys = None
        if x["cls"] in ("keyboardPedalPed", "keyboardPedalUp"):
            best_gap = 1e9
            for si_p, sst_p in enumerate(systems):
                s_bot = max(float(s["y_bottom"]) for s in sst_p)
                gap = cy - s_bot
                if 0.0 <= gap <= 8.0 * sys_d_meds[si_p] and gap < best_gap:
                    best_gap = gap
                    chosen_sys = si_p
        if chosen_sys is None:
            chosen_sys = _sys_by_y(cy)
        if chosen_sys is not None:
            sys_expr_by_sys[chosen_sys].append(x)

    return staff_dets_by_sys, sys_stems_by_sys, sys_beams_by_sys, sys_flags_by_sys, sys_expr_by_sys


def reconstruct_score(
    gray: np.ndarray,
    dets: list[dict],
    default_time_sig: tuple[int, int] = (4, 4),
    _force_explicit_ts: bool = False,
    initial_state: dict | None = None,
    vector_hints: dict | None = None,
    beam_polys: list[dict] | None = None,
    soft_beat_mode: bool = False,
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
    systems, sys_connector_spans = group_systems_and_parts(staves, by_cls.get("brace", []), barlines, dark=dark)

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
            {**dict(init_ps[min(pi, len(init_ps) - 1)]), "cancel_fifths": init_ps[min(pi, len(init_ps) - 1)].get("cancel_fifths")}
            for pi in range(n_parts)
        ]
        has_explicit_ts = _force_explicit_ts or bool(initial_state.get("has_explicit_ts", False))
    else:
        part_state = [
            {"clef": ("clefG" if pi == 0 else "clefF", None), "key_sharps": 0, "cancel_fifths": None, "time_sig": default_time_sig}
            for pi in range(n_parts)
        ]
        has_explicit_ts = _force_explicit_ts
    pending_next_sys_ks: list[tuple[int, int | None] | None] = [None] * n_parts
    raw_measure_ends: list[float] = []

    rendered_clef = [part_state[pi]["clef"] for pi in range(n_parts)]
    rendered_ts = [part_state[pi]["time_sig"] for pi in range(n_parts)]
    rendered_ks = [part_state[pi]["key_sharps"] for pi in range(n_parts)]
    score_meas_idx = 0
    global_beat = Fraction(0, 1)
    total_notes = 0
    total_dyns = 0
    total_hps = 0
    total_pedals = 0
    total_special_barlines = 0
    page_onset_map: list[tuple[int, float, int, int, float, object, float]] = []
    page_ties: list[tuple[int, dict, int, float, float]] = []
    measures_x_by_sys: list[list[tuple[float, float]]] = []
    hdr_end_x_by_sys: list[float | None] = []
    measure_eff_beats: dict[int, float] = {}
    # 收集所有待用符号(除 staff/brace/barline)
    sys_sym_pool = [d for d in norm_dets if d["cls"] not in ("staff", "brace", "barline")]

    # 全局物理证据驱动的谱表/系统归属(零硬裁切、零双系统重复、加线链穿透中点归属!)
    staff_dets_by_sys, sys_stems_by_sys, sys_beams_by_sys, sys_flags_by_sys, sys_expr_by_sys = (
        _assign_symbols_to_staves(systems, sys_sym_pool, dark)
    )

    for sys_idx, sys_st in enumerate(systems):
        sys_d = float(np.median([s["d_staff"] for s in sys_st]))
        sy1_b = min(s["y_top"] for s in sys_st)
        sy2_b = max(s["y_bottom"] for s in sys_st)
        bar_y1, bar_y2 = sy1_b - 2.0 * sys_d, sy2_b + 2.0 * sys_d

        staff_dets = staff_dets_by_sys[sys_idx]
        sys_stems = sys_stems_by_sys[sys_idx]
        sys_beams = sys_beams_by_sys[sys_idx]
        sys_flags = sys_flags_by_sys[sys_idx]
        sys_exprs = sys_expr_by_sys[sys_idx]

        # 亚像素几何小节线兜底 + 经墨迹与音符头验证的高置信 YOLO 小节线合并
        sys_nh = [x for s_list in staff_dets for x in s_list if x["cls"].startswith("notehead")]
        sys_hdr = [x for s_list in staff_dets for x in s_list if x["cls"].startswith(("clef", "key", "timeSig"))]
        geom_bars = detect_barlines_geom(gray, sys_st, sys_nh, sys_hdr, dark=dark)
        raw_yolo_bars = [
            b for b in barlines
            if b.get("conf", 1.0) >= 0.45 and b["y2"] >= bar_y1 and b["y1"] <= bar_y2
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
            if vb["y2"] >= bar_y1 and vb["y1"] <= bar_y2
            and vb["cx"] > min(s["x1"] for s in sys_st) + 2.2 * sys_d
            and not any(nh["x1"] - 1.5 <= vb["cx"] <= nh["x2"] + 1.5 for nh in sys_nh)
        ])
        if not measures_x:
            continue

        def _nearest_staff_idx(cy: float) -> int:
            return min(
                range(len(sys_st)),
                key=lambda i: 0.0 if sys_st[i]["y_top"] <= cy <= sys_st[i]["y_bottom"]
                else min(abs(cy - sys_st[i]["y_top"]), abs(cy - sys_st[i]["y_bottom"])),
            )

        # 本系统的音符 x -> (x, part_idx, meas_num, beat_off, m21_obj, note_cy) 映射，供力度/hairpin/连音线/踏板吸附
        sys_onset_map: list[tuple[float, int, int, float, object, float]] = []
        kept_measures_x: list[tuple[float, float]] = []
        hdr_end_x_first: float | None = None
        popped_opening_repeat = False
        sys_repeat_dots = [x for x in sys_exprs if x["cls"] == "repeatDot"]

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

        sys_start_consumed_ks: list[set[int]] = [set() for _ in sys_st]
        sys_trailing_ks_updated: list[bool] = [False] * n_parts
        for si, st in enumerate(sys_st):
            if pending_next_sys_ks[si] is not None:
                p_ks, p_cancel = pending_next_sys_ks[si]
                part_state[si]["key_sharps"] = p_ks
                part_state[si]["cancel_fifths"] = p_cancel
                pending_next_sys_ks[si] = None
            prev_ks = int(part_state[si]["key_sharps"])
            new_ks, cancel_f, c_ids = _detect_key_signature_change(
                staff_dets[si], st, measures_x[0][0], measures_x[0][1],
                prev_ks, is_system_start=True,
            )
            sys_start_consumed_ks[si] = c_ids
            if new_ks is not None:
                part_state[si]["key_sharps"] = new_ks
                if cancel_f is not None or new_ks != prev_ks:
                    part_state[si]["cancel_fifths"] = cancel_f

        for si, st in enumerate(sys_st):
            cl_lim = min(measures_x[0][1], measures_x[0][0] + 8 * st["d_staff"])
            cl_cands = sorted(
                [x for x in staff_dets[si] if x["cls"] in PITCH_CLEFS and float(x.get("conf", 1.0)) >= 0.35 and x["cx"] < cl_lim],
                key=lambda x: x["cx"],
            )
            if cl_cands:
                part_state[si]["clef"] = make_clef_tuple(cl_cands[0], st)

        for mx1, mx2 in measures_x:
            mi_local = len(meas_durations)
            g_meas_num = score_meas_idx + mi_local + 1
            prev_rendered_clef = list(rendered_clef)
            prev_rendered_ks = list(rendered_ks)
            prev_rendered_ts = list(rendered_ts)
            ks_before_bar = [part_state[pi]["key_sharps"] for pi in range(n_parts)]
            cancel_before_bar = [part_state[pi].get("cancel_fifths") for pi in range(n_parts)]
            bar_ks_changed = [False] * n_parts
            bar_cancel_used: list[int | None] = [None] * n_parts
            consumed_ks_ids_by_staff: list[set[int]] = [
                set(sys_start_consumed_ks[si]) if mi_local == 0 else set()
                for si in range(len(sys_st))
            ]
            # 检测本小节内是否有中途拍号/调号变化
            for si, st in enumerate(sys_st):
                ts_mid = [x for x in staff_dets[si] if x["cls"].startswith("timeSig") and mx1 <= x["cx"] < mx2]
                parsed_mid = _parse_timesig_digits(ts_mid, st)
                if parsed_mid and (mi_local > 0 or parsed_mid != sys_ts):
                    has_explicit_ts = True
                    sys_ts = parsed_mid
                    for pi2 in range(n_parts):
                        part_state[pi2]["time_sig"] = sys_ts
                    break
            if mi_local > 0:
                for si, st in enumerate(sys_st):
                    prev_ks = int(part_state[si]["key_sharps"])
                    new_ks, cancel_f, c_ids = _detect_key_signature_change(
                        staff_dets[si], st, mx1, mx2,
                        prev_ks, is_system_start=False,
                    )
                    consumed_ks_ids_by_staff[si] |= c_ids
                    if new_ks is not None and new_ks != prev_ks:
                        part_state[si]["key_sharps"] = new_ks
                        part_state[si]["cancel_fifths"] = cancel_f
                        bar_ks_changed[si] = True

            num, den = sys_ts
            meas_beats = num * (4.0 / den)

            for pi in range(n_parts):
                m = m21stream.Measure(number=g_meas_num)
                if pi == 0 and sys_idx > 0 and mi_local == 0:
                    m.insert(0.0, m21layout.SystemLayout(isNew=True))
                if g_meas_num == 1:
                    m.insert(0.0, make_m21_clef(part_state[pi]["clef"]))
                    rendered_clef[pi] = part_state[pi]["clef"]
                    m.insert(0.0, m21key.KeySignature(part_state[pi]["key_sharps"]))
                    rendered_ks[pi] = part_state[pi]["key_sharps"]
                    part_state[pi]["cancel_fifths"] = None
                    m.insert(0.0, m21meter.TimeSignature(f"{num}/{den}"))
                    rendered_ts[pi] = (num, den)
                else:
                    if part_state[pi]["clef"] != rendered_clef[pi]:
                        m.insert(0.0, make_m21_clef(part_state[pi]["clef"]))
                        rendered_clef[pi] = part_state[pi]["clef"]
                    if part_state[pi]["key_sharps"] != rendered_ks[pi]:
                        ks_obj = m21key.KeySignature(part_state[pi]["key_sharps"])
                        cf = part_state[pi].get("cancel_fifths")
                        if cf is not None and int(cf) != 0:
                            ks_obj._delight_cancel_fifths = int(cf)
                            bar_cancel_used[pi] = int(cf)
                        part_state[pi]["cancel_fifths"] = None
                        m.insert(0.0, ks_obj)
                        rendered_ks[pi] = part_state[pi]["key_sharps"]
                    if (num, den) != rendered_ts[pi]:
                        m.insert(0.0, m21meter.TimeSignature(f"{num}/{den}"))
                        rendered_ts[pi] = (num, den)
                part_measures[pi].append(m)

            # 第一遍: 解码本小节所有谱表的事件与声部（先保留原始声部，待弱起/延音号/弱结束判定后再跑 DP！）
            raw_voices_by_staff: list[list[list[dict]]] = []
            fermata_staves = 0
            grace_by_staff: list[list[tuple[float, m21pitch.Pitch, bool]]] = []
            clef_changes_by_staff: list[list[tuple[float, tuple]]] = []

            for si, st in enumerate(sys_st):
                d = st["d_staff"]
                mdets = [x for x in staff_dets[si] if mx1 <= x["cx"] < mx2]

                # 小节内按 x 精确应用谱号切换(仅允许真实音高谱号、避开谱首/调号/拍号区防 ¢/C 误检为 clefG)
                init_clef = part_state[si]["clef"]
                c_ks_ids = consumed_ks_ids_by_staff[si]
                hdr_boxes = [
                    x for x in mdets
                    if x["cls"].startswith(("timeSig", "key")) or id(x) in c_ks_ids
                ]
                if mi_local == 0:
                    hdr_end_x = max([mx1 + 6.0 * d] + [float(hb["x2"]) for hb in hdr_boxes if float(hb["cx"]) < mx1 + 16.0 * d])
                elif c_ks_ids:
                    hdr_end_x = max([mx1 - 1.0] + [float(hb["x2"]) for hb in hdr_boxes if id(hb) in c_ks_ids])
                else:
                    hdr_end_x = mx1 - 1.0
                raw_cl_ch = sorted(
                    [
                        x for x in mdets
                        if x["cls"] in PITCH_CLEFS
                        and float(x.get("conf", 1.0)) >= 0.45
                        and float(x["cx"]) > hdr_end_x + 0.5 * d
                        and not any(
                            abs(float(x["cx"]) - float(hb["cx"])) <= 1.2 * d
                            and abs(float(x["cy"]) - float(hb["cy"])) <= 2.2 * d
                            for hb in hdr_boxes
                        )
                    ],
                    key=lambda x: float(x.get("conf", 1.0)),
                    reverse=True,
                )
                clef_changes: list[dict] = []
                for cc in raw_cl_ch:
                    if any(abs(cc["cx"] - k["cx"]) <= 1.2 * d for k in clef_changes):
                        continue
                    clef_changes.append(cc)
                clef_changes.sort(key=lambda x: x["cx"])
                clef_changes_by_staff.append([(cc["cx"], make_clef_tuple(cc, st)) for cc in clef_changes])

                def _clef_at_x(x_pos: float):
                    cur_c = init_clef
                    for cc in clef_changes:
                        if cc["cx"] < x_pos:
                            cur_c = make_clef_tuple(cc, st)
                        else:
                            break
                    return cur_c

                if clef_changes:
                    part_state[si]["clef"] = make_clef_tuple(clef_changes[-1], st)

                nh_all_raw = [x for x in mdets if x["cls"].startswith("notehead") and "Small" not in x["cls"]]
                nh_grace_raw = [x for x in mdets if x["cls"].startswith("notehead") and "Small" in x["cls"]]
                grace_sym_boxes = [
                    x for x in mdets
                    if x["cls"].startswith(("graceNoteAcciaccatura", "graceNoteAppoggiatura"))
                    and float(x.get("conf", 1.0)) >= 0.30
                ]
                # 跨类去重倚音(*Small)与普通音符头(如 M04 Small 0.90 vs Normal 0.56)
                drop_norm: set[int] = set()
                nh_grace: list[dict] = []
                for gh in nh_grace_raw:
                    gconf = float(gh.get("conf", 1.0))
                    ov_norms = [
                        (i, nh) for i, nh in enumerate(nh_all_raw)
                        if abs(gh["cx"] - nh["cx"]) <= 0.65 * d and abs(gh["cy"] - nh["cy"]) <= 0.65 * d
                    ]
                    if not ov_norms:
                        nh_grace.append(gh)
                    else:
                        best_ni, best_nh = max(ov_norms, key=lambda t: float(t[1].get("conf", 1.0)))
                        if gconf >= float(best_nh.get("conf", 1.0)) - 0.05:
                            for ni, _ in ov_norms:
                                drop_norm.add(ni)
                            nh_grace.append(gh)
                # 若 graceNoteAcciaccatura/Appoggiatura 框命中较小/低置信普通音符头，提升为倚音避免混入主旋律
                for gsb in grace_sym_boxes:
                    gx1_s, gy1_s, gx2_s, gy2_s = float(gsb["x1"]), float(gsb["y1"]), float(gsb["x2"]), float(gsb["y2"])
                    if any(gx1_s - 0.4 * d <= gh["cx"] <= gx2_s + 0.4 * d and gy1_s - 0.4 * d <= gh["cy"] <= gy2_s + 0.4 * d for gh in nh_grace):
                        continue
                    for i, nh in enumerate(nh_all_raw):
                        if i in drop_norm:
                            continue
                        nw = float(nh["x2"]) - float(nh["x1"])
                        nh_h = float(nh["y2"]) - float(nh["y1"])
                        if (
                            gx1_s - 0.3 * d <= nh["cx"] <= gx2_s + 0.3 * d
                            and gy1_s - 0.3 * d <= nh["cy"] <= gy2_s + 0.3 * d
                            and (max(nw, nh_h) <= 0.85 * d or float(nh.get("conf", 1.0)) < 0.85)
                        ):
                            drop_norm.add(i)
                            nh_grace.append(nh)
                            break
                nh_all = _dedup_noteheads_cross_class(
                    [
                        nh for i, nh in enumerate(nh_all_raw)
                        if i not in drop_norm
                        # Guard 1: 防止谱首 C / ¢ 拍号被误检为全音符头 (noteheadWhole*)
                        and not (
                            "Whole" in nh["cls"]
                            and any(
                                abs(float(nh["cx"]) - float(hb["cx"])) <= 1.2 * d
                                and abs(float(nh["cy"]) - float(hb["cy"])) <= 1.6 * d
                                for hb in hdr_boxes
                                if hb["cls"].startswith("timeSig")
                            )
                        )
                        # Guard 2: 防止反复记号圆点/粗小节线边缘被误检为黑音符头
                        and not (
                            "Whole" not in nh["cls"]
                            and float(nh.get("conf", 1.0)) < 0.70
                            and (abs(float(nh["cx"]) - mx1) <= 0.60 * d or abs(float(nh["cx"]) - mx2) <= 0.60 * d)
                        )
                        # Guard 3: 防止高置信调号还原/升降号(如 keyNatural)被 full159 低置信误检为黑音符头
                        and not (
                            float(nh.get("conf", 1.0)) < 0.65
                            and any(
                                hb["cls"] in ("keyNatural", "keySharp", "keyFlat")
                                and float(hb.get("conf", 1.0)) >= 0.60
                                and abs(float(nh["cx"]) - float(hb["cx"])) <= 0.55 * d
                                and abs(float(nh["cy"]) - float(hb["cy"])) <= 0.90 * d
                                for hb in hdr_boxes
                            )
                        )
                    ],
                    d,
                )

                stems = [
                    s for s in sys_stems
                    if s["x2"] >= mx1 - 0.5 * d and s["x1"] <= mx2 + 0.5 * d
                    and s["y2"] >= st["y_top"] - 8.0 * d and s["y1"] <= st["y_bottom"] + 8.0 * d
                ]
                beams = [b for b in sys_beams if b["x2"] >= mx1 - 0.5 * d and b["x1"] <= mx2 + 0.5 * d]
                flags = [f for f in sys_flags if f["x2"] >= mx1 - 0.5 * d and f["x1"] <= mx2 + 0.5 * d]
                dots = [x for x in mdets if x["cls"] == "augmentationDot"]
                accids = _dedup_accidentals(
                    [x for x in mdets if x["cls"] in ACCID_ALTER and id(x) not in c_ks_ids],
                    d,
                )
                rests = [x for x in mdets if x["cls"] in REST_DUR]
                tup_b = [x for x in mdets if x["cls"] == "tupletBracket"]
                tup_n = [x for x in mdets if x["cls"].startswith("tuplet") and x["cls"] != "tupletBracket"]
                ottavas = [
                    x for x in staff_dets[si]
                    if x["cls"] == "ottavaBracket"
                    and float(x["x2"]) >= mx1 - 0.5 * d and float(x["x1"]) <= mx2 + 0.5 * d
                ]

                used_accids: set[int] = set()
                used_dots: set[int] = set()
                meas_accids: dict[tuple[str, int], float] = {}

                chord_evs = _attach_noteheads_to_chords(nh_all, stems, d)
                chord_evs.sort(key=lambda e: e["x"])

                # 若提供平行四边形 Beam-OBB 预测框，优先用其精确交点计数与分组；否则回退基础 AABB 符杠逻辑
                meas_beam_polys: list[dict] = []
                if beam_polys:
                    meas_beam_polys = [
                        bp for bp in beam_polys
                        if float(bp["x2"]) >= mx1 - 0.6 * d and float(bp["x1"]) <= mx2 + 0.6 * d
                        and max(float(bp["y1"]), float(bp["y2"])) >= st["y_top"] - 6.0 * d
                        and min(float(bp["y1"]), float(bp["y2"])) <= st["y_bottom"] + 6.0 * d
                    ]
                if meas_beam_polys:
                    from omr.beam_obb import count_beams_and_groups_from_parallelograms
                    beam_counts, beam_groups = count_beams_and_groups_from_parallelograms(
                        chord_evs, meas_beam_polys, d,
                    )
                    for i, ev in enumerate(chord_evs):
                        ev["beam_count"] = beam_counts[i]
                else:
                    # 保留物理符杠分组（谁和谁在一个符柄下）
                    beam_groups = _build_beam_groups(chord_evs, beams, d)

                # 收紧跳音匹配：conf>=0.42 + 垂直位于音符头外部 0.45*d..3.5*d，避免附点误当跳音
                artics = [
                    x for x in mdets
                    if x["cls"].startswith(("artic", "fermata")) and float(x.get("conf", 1.0)) >= 0.42
                ]
                if artics and chord_evs:
                    for a in artics:
                        best_ev = None
                        best_dx = 0.75 * d
                        for ev_cand in chord_evs:
                            dx = abs(a["cx"] - ev_cand["x"])
                            if dx <= best_dx:
                                dy = min(abs(a["cy"] - h["cy"]) for h in ev_cand["noteheads"])
                                if 0.45 * d <= dy <= 3.5 * d:
                                    best_dx = dx
                                    best_ev = ev_cand
                        if best_ev is not None:
                            best_ev.setdefault("artics", []).append(a["cls"])

                # 计算每个音符的物理符杠数，并在三连音连符柄内做一致性统一
                if not meas_beam_polys:
                    beam_counts = [0] * len(chord_evs)
                    for i, ev in enumerate(chord_evs):
                        if ev["stem"] is not None:
                            nb = _count_beams_on_stem(ev["stem"], beams, ev["stem_dir"], d, dark=dark, staff=st)
                            beam_counts[i] = nb
                            ev["beam_count"] = nb
                for idxs in beam_groups:
                    if len(idxs) == 3:
                        gx1 = min(chord_evs[i]["x"] for i in idxs)
                        gx2 = max(chord_evs[i]["x"] for i in idxs)
                        has_tup3 = any(
                            gx1 - 1.5 * d <= tn["cx"] <= gx2 + 1.5 * d and tn["cls"] == "tuplet3"
                            for tn in tup_n
                        ) or any(
                            tb["x1"] - 0.8 * d <= gx1 and gx2 <= tb["x2"] + 0.8 * d
                            for tb in tup_b
                        )
                        if has_tup3:
                            max_nb = max(beam_counts[i] for i in idxs)
                            if max_nb > 0:
                                for i in idxs:
                                    beam_counts[i] = max_nb
                                    chord_evs[i]["beam_count"] = max_nb
                    elif len(idxs) > 3 and not meas_beam_polys:
                        for tn in tup_n:
                            if tn["cls"] != "tuplet3":
                                continue
                            best_sub = None
                            best_dist = 1e9
                            for s_pos in range(len(idxs) - 2):
                                sub = idxs[s_pos : s_pos + 3]
                                sx1 = min(chord_evs[i]["x"] for i in sub)
                                sx2 = max(chord_evs[i]["x"] for i in sub)
                                if not (sx1 - 1.2 * d <= tn["cx"] <= sx2 + 1.2 * d):
                                    continue
                                if max(beam_counts[i] for i in sub) <= 0:
                                    continue
                                dist = abs(0.5 * (sx1 + sx2) - float(tn["cx"]))
                                if dist < best_dist:
                                    best_dist = dist
                                    best_sub = sub
                            if best_sub is not None:
                                max_nb = max(beam_counts[i] for i in best_sub)
                                for i in best_sub:
                                    beam_counts[i] = max_nb
                                    chord_evs[i]["beam_count"] = max_nb

                rests = _dedup_rests(rests, chord_evs, d)
                # 合并音符和休止的 x 左边界列表，禁止附点越过下一事件去偷附点
                event_x1s = sorted(
                    [min(h["x1"] for h in ev["noteheads"]) for ev in chord_evs]
                    + [r["x1"] for r in rests]
                )

                event_x2s = sorted(
                    [max(h["x2"] for h in ev["noteheads"]) for ev in chord_evs]
                    + [r["x2"] for r in rests]
                )

                def _next_x1_after(cur_x2: float) -> float | None:
                    for x1_c in event_x1s:
                        if x1_c > cur_x2 + 0.05 * d:
                            return x1_c
                    return None

                def _prev_x2_before(cur_x1: float) -> float | None:
                    prev_x = None
                    for x2_c in event_x2s:
                        if x2_c < cur_x1 - 0.35 * d:
                            prev_x = x2_c
                        else:
                            break
                    return prev_x

                raw_durs: list[float] = []
                raw_dots: list[int] = []
                for i, ev in enumerate(chord_evs):
                    hs = ev["noteheads"]
                    first_cls = hs[0]["cls"]
                    ev["has_flag"] = False
                    if "DoubleWhole" in first_cls:
                        base_dur = 8.0
                    elif "Whole" in first_cls:
                        base_dur = 4.0
                    elif "Half" in first_cls:
                        base_dur = 2.0
                    else:
                        base_dur = 1.0
                        if ev["stem"] is not None:
                            nb = beam_counts[i]
                            if nb > 0:
                                base_dur = 1.0 / (2 ** nb)
                            else:
                                fd = _flag_dur_on_stem(ev["stem"], flags, ev["stem_dir"], d)
                                if fd is not None:
                                    base_dur = fd
                                    ev["has_flag"] = True
                    max_x2 = max(h["x2"] for h in hs)
                    n_dots = _count_dots_for_event(
                        max_x2, [h["cy"] for h in hs], dots, d,
                        used_dots=used_dots, next_ev_x1=_next_x1_after(max_x2),
                    )
                    if n_dots == 1:
                        base_dur *= 1.5
                    elif n_dots >= 2:
                        base_dur *= 1.75
                    raw_durs.append(base_dur)
                    raw_dots.append(n_dots)

                # 安全三连音校验 + 支持大符杠组内的 3 音子序列 (如 [附点8分, 32分, 32分, 32分]) 与 32/64 分三连音
                scaled_idx: set[int] = set()
                tup_gid_counter = 0

                def _is_valid_tuplet_sum(s_val: float) -> bool:
                    return s_val > 0 and abs(s_val * 32.0 - round(s_val * 32.0)) <= 0.08

                for tb in tup_b:
                    tb_cx = 0.5 * (float(tb["x1"]) + float(tb["x2"]))
                    ratio = _tuplet_ratio_at(tb_cx, [tb], tup_n, d)
                    if not ratio:
                        continue
                    grp_idxs = [
                        i for i, ev in enumerate(chord_evs)
                        if i not in scaled_idx
                        and raw_dots[i] == 0
                        and float(tb["x1"]) - 0.45 * d <= ev["x"] <= float(tb["x2"]) + 0.45 * d
                    ]
                    if len(grp_idxs) > ratio[0]:
                        # Trim to contiguous ratio[0] notes sharing equal raw_durs closest to bracket center
                        best_sub = None
                        best_d = 1e9
                        for s_pos in range(len(grp_idxs) - ratio[0] + 1):
                            sub = grp_idxs[s_pos : s_pos + ratio[0]]
                            d0 = raw_durs[sub[0]]
                            if any(abs(raw_durs[k] - d0) > 1e-4 for k in sub):
                                continue
                            scx = 0.5 * (chord_evs[sub[0]]["x"] + chord_evs[sub[-1]]["x"])
                            dist = abs(scx - tb_cx)
                            if dist < best_d:
                                best_d = dist
                                best_sub = sub
                        if best_sub is not None:
                            grp_idxs = best_sub
                    elif 0 < len(grp_idxs) < ratio[0]:
                        dom_bc = Counter(beam_counts[i] for i in grp_idxs).most_common(1)[0][0]
                        grp_idxs = [
                            i for i, ev in enumerate(chord_evs)
                            if i not in scaled_idx
                            and raw_dots[i] == 0
                            and beam_counts[i] == dom_bc
                            and float(tb["x1"]) - 0.85 * d <= ev["x"] <= float(tb["x2"]) + 0.85 * d
                        ]
                    if len(grp_idxs) < 2:
                        continue
                    sum_scaled = sum(raw_durs[i] * (ratio[1] / ratio[0]) for i in grp_idxs)
                    if _is_valid_tuplet_sum(sum_scaled):
                        tg_tag = (si, g_meas_num, tup_gid_counter)
                        tup_gid_counter += 1
                        for i in grp_idxs:
                            raw_durs[i] *= ratio[1] / ratio[0]
                            chord_evs[i]["tuplet_group"] = tg_tag
                            scaled_idx.add(i)

                for idxs in beam_groups:
                    if len(idxs) < 3:
                        continue
                    gx1 = min(chord_evs[i]["x"] for i in idxs)
                    gx2 = max(chord_evs[i]["x"] for i in idxs)
                    for tn in tup_n:
                        if tn["cls"] != "tuplet3":
                            continue
                        if not (gx1 - 1.5 * d <= float(tn["cx"]) <= gx2 + 1.5 * d):
                            continue
                        # Choose best contiguous 3-note undotted equal-dur sub-run with beam_count >= 1
                        best_sub = None
                        best_d = 1e9
                        for s_pos in range(len(idxs) - 2):
                            sub = idxs[s_pos : s_pos + 3]
                            if any(i in scaled_idx or raw_dots[i] > 0 for i in sub):
                                continue
                            b0 = beam_counts[sub[0]]
                            d0 = raw_durs[sub[0]]
                            if b0 < 1 or any(beam_counts[k] != b0 or abs(raw_durs[k] - d0) > 1e-4 for k in sub):
                                continue
                            sum_scaled = sum(raw_durs[k] * (2.0 / 3.0) for k in sub)
                            if not _is_valid_tuplet_sum(sum_scaled):
                                continue
                            scx = 0.5 * (chord_evs[sub[0]]["x"] + chord_evs[sub[-1]]["x"])
                            dist = abs(scx - float(tn["cx"]))
                            if dist < best_d:
                                best_d = dist
                                best_sub = sub
                        if best_sub is not None:
                            tg_tag = (si, g_meas_num, tup_gid_counter)
                            tup_gid_counter += 1
                            for k in best_sub:
                                raw_durs[k] *= 2.0 / 3.0
                                chord_evs[k]["tuplet_group"] = tg_tag
                                scaled_idx.add(k)

                # 按拍位竖直切片联合分配变音记号(最优 1-to-1 行对应，兼容多声部同拍与密集和弦错列前缀)
                chord_alters: list[list[float | None]] = [[None] * len(ev["noteheads"]) for ev in chord_evs]
                if chord_evs and accids:
                    slices: list[list[int]] = []
                    for ci, ev in enumerate(chord_evs):
                        if slices and ev["x"] - chord_evs[slices[-1][0]]["x"] <= 0.95 * d:
                            slices[-1].append(ci)
                        else:
                            slices.append([ci])
                    for sl in slices:
                        slice_hs: list[dict] = []
                        owners: list[tuple[int, int]] = []
                        for ci in sl:
                            for hi, h in enumerate(chord_evs[ci]["noteheads"]):
                                slice_hs.append(h)
                                owners.append((ci, hi))
                        slice_x1_min = min(h["x1"] for h in slice_hs)
                        assigned = _assign_chord_accidentals(
                            slice_hs, accids, used_accids, d,
                            prev_ev_x2=_prev_x2_before(slice_x1_min),
                        )
                        for (ci, hi), exp_alt in zip(owners, assigned):
                            chord_alters[ci][hi] = exp_alt

                events = []
                for i, ev in enumerate(chord_evs):
                    hs = ev["noteheads"]
                    base_dur = raw_durs[i]
                    ott = 0
                    for ov in ottavas:
                        if ov["x1"] <= ev["x"] <= ov["x2"]:
                            ott = 12 if ov["cy"] < st["y_top"] else -12
                            break
                    pitches = []
                    for h, exp_alt in zip(hs, chord_alters[i]):
                        p = decode_pitch(
                            h["cy"], st, _clef_at_x(h["cx"]),
                            part_state[si]["key_sharps"], meas_accids,
                            explicit_alter=exp_alt, ottava_semis=ott,
                        )
                        pitches.append(p)
                    ev["pitches"] = pitches
                    ev["dur"] = base_dur
                    rconfs = [float(h.get("conf", 1.0)) for h in hs]
                    if ev.get("stem") is not None:
                        rconfs.append(float(ev["stem"].get("conf", 1.0)))
                    ev["rhythm_conf"] = min(rconfs) if rconfs else 0.85
                    events.append(ev)

                for r in rests:
                    rd = REST_DUR[r["cls"]]
                    if rd is None:
                        rd = meas_beats
                    nd = _count_dots_for_event(
                        r["x2"], [r["cy"]], dots, d,
                        used_dots=used_dots, next_ev_x1=_next_x1_after(r["x2"]),
                    )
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
                        "rhythm_conf": float(r.get("conf", 0.85)),
                        "stem_dir": "none",
                        "noteheads": [],
                    })

                mid_y = 0.5 * (st["y_top"] + st["y_bottom"])
                vlist = _separate_voices(events, meas_beats, d, staff_mid_y=mid_y)
                if any("fermata" in x["cls"].lower() for x in mdets):
                    fermata_staves += 1
                raw_voices_by_staff.append(vlist)
                # 装饰音先解码音高、x 与短/长倚音 slash 属性，稍后分组挂靠前/后倚音
                gr_list = []
                for gh in sorted(nh_grace, key=lambda h: float(h["cx"])):
                    exp_alt = _find_accidental_for_nh(
                        gh, accids, used_accids, d,
                        prev_ev_x2=_prev_x2_before(gh["x1"]),
                    )
                    gp = decode_pitch(
                        gh["cy"], st, _clef_at_x(gh["cx"]),
                        part_state[si]["key_sharps"], meas_accids, explicit_alter=exp_alt,
                    )
                    is_slash = any(
                        gsb["cls"].startswith("graceNoteAcciaccatura")
                        and float(gsb["x1"]) - 0.8 * d <= float(gh["cx"]) <= float(gsb["x2"]) + 0.8 * d
                        and float(gsb["y1"]) - 1.5 * d <= float(gh["cy"]) <= float(gsb["y2"]) + 1.5 * d
                        for gsb in grace_sym_boxes
                    )
                    gr_list.append((gh["cx"], gp, is_slash))
                grace_by_staff.append(gr_list)

            # 过滤系统末尾的空提示条(如警告性调号窄格 55px), 避免多出假小节破坏拍号/对齐
            meas_is_empty = (
                all(len(v) == 0 for voices in raw_voices_by_staff for v in voices)
                and all(len(g) == 0 for g in grace_by_staff)
            )
            if meas_is_empty and (mx2 - mx1) < 5.0 * sys_d:
                if len(kept_measures_x) == 0:
                    bt_pop = _classify_barline_geom(
                        dark, sys_st, mx2, sys_d, sys_repeat_dots, sys_nh,
                    )
                    if bt_pop in ("repeat_start", "repeat_both"):
                        popped_opening_repeat = True
                else:
                    for pi in range(n_parts):
                        if bar_ks_changed[pi]:
                            sys_trailing_ks_updated[pi] = True
                rendered_clef = prev_rendered_clef
                rendered_ks = prev_rendered_ks
                rendered_ts = prev_rendered_ts
                for pi in range(n_parts):
                    if bar_ks_changed[pi]:
                        if bar_cancel_used[pi] is not None:
                            part_state[pi]["cancel_fifths"] = bar_cancel_used[pi]
                    elif part_state[pi]["key_sharps"] == ks_before_bar[pi]:
                        part_state[pi]["cancel_fifths"] = cancel_before_bar[pi]
                for pi in range(n_parts):
                    part_measures[pi].pop()
                continue
            if len(kept_measures_x) == 0:
                hdr_cands = [
                    float(hb["x2"]) for si_h in range(len(sys_st))
                    for hb in staff_dets[si_h]
                    if mx1 <= float(hb["cx"]) < mx2 and hb["cls"].startswith(("clef", "key", "timeSig"))
                ]
                hdr_end_x_first = max(hdr_cands) if hdr_cands else (mx1 + 4.0 * sys_d)
            kept_measures_x.append((mx1, mx2))

            # 通用弱起(pickup) / 延音号分段 / 反复与结尾弱结束(incomplete ending)小节拍数识别
            left_bt = (
                _classify_barline_geom(dark, sys_st, mx1, sys_d, sys_repeat_dots, sys_nh)
                if (len(kept_measures_x) > 1 or popped_opening_repeat)
                else "regular"
            )
            right_bt = _classify_barline_geom(dark, sys_st, mx2, sys_d, sys_repeat_dots, sys_nh)
            is_pickup_like = (g_meas_num == 1) or (left_bt in ("repeat_start", "repeat_end", "repeat_both")) or (
                len(kept_measures_x) == 1 and popped_opening_repeat
            )
            is_last_bar_of_page = (
                sys_idx == len(systems) - 1
                and abs(mx2 - measures_x[-1][1]) <= 1.0
            )
            is_ending_like = (
                fermata_staves >= max(1, int(math.ceil(0.5 * len(sys_st))))
                or right_bt in ("final", "double", "repeat_end", "repeat_both")
                or is_last_bar_of_page
            )
            eff_meas_beats = meas_beats
            if (is_pickup_like or is_ending_like) and raw_voices_by_staff:
                raw_sums = [
                    sum(float(e.get("dur", 0.0)) for e in vl[0])
                    for vl in raw_voices_by_staff
                    if vl and vl[0]
                ]
                short_vals = [round(rs * 4.0) / 4.0 for rs in raw_sums if 0.25 <= rs <= meas_beats - 0.25]
                if short_vals:
                    best_cand = max(
                        set(short_vals),
                        key=lambda c: (sum(1 for rs in raw_sums if abs(rs - c) <= 0.25), -c),
                    )
                    n_agree = sum(1 for rs in raw_sums if abs(rs - best_cand) <= 0.25)
                    if n_agree >= max(1, int(math.ceil(0.5 * len(raw_sums)))):
                        eff_meas_beats = best_cand
            measure_eff_beats[g_meas_num] = float(eff_meas_beats)

            voices_by_staff: list[list[list[dict]]] = []
            for vlist in raw_voices_by_staff:
                if has_explicit_ts and not soft_beat_mode:
                    vlist = [_optimize_voice_rhythm_dp(vv, eff_meas_beats) for vv in vlist]
                voices_by_staff.append(vlist)

            # 第二遍: ECV 跨谱表 x 坐标垂直拍位同步 + 零漂移小节拍数不变量（保护合法弱起/弱结束不补假休止!）
            offsets = _align_measure_voices_by_x(voices_by_staff, sys_d, eff_meas_beats)
            declared_ql = _safe_ql(meas_beats)
            eff_ql = _safe_ql(eff_meas_beats)
            clamp_limit = eff_ql if has_explicit_ts else None
            if has_explicit_ts and eff_ql < declared_ql:
                pad_amt = float(declared_ql - eff_ql)
                for pi_p in range(n_parts):
                    if is_pickup_like and not is_ending_like:
                        part_measures[pi_p][mi_local].paddingLeft = pad_amt
                    else:
                        part_measures[pi_p][mi_local].paddingRight = pad_amt
            max_end = Fraction(0, 1)
            voice_ends: list[float] = []

            def _clip_ev_dur(off_fr: Fraction, ql_fr: Fraction):
                if clamp_limit is not None:
                    if off_fr >= clamp_limit:
                        return None
                    if off_fr + ql_fr > clamp_limit:
                        rem = clamp_limit - off_fr
                        if rem <= 0:
                            return None
                        cand = _safe_ql(float(rem))
                        if cand <= rem:
                            return cand
                        for d_cand in (
                            Fraction(3, 1), Fraction(2, 1), Fraction(3, 2),
                            Fraction(1, 1), Fraction(3, 4), Fraction(1, 2),
                            Fraction(3, 8), Fraction(1, 4), Fraction(1, 8),
                            Fraction(1, 16),
                        ):
                            if d_cand <= rem:
                                return d_cand
                        return rem
                return ql_fr

            for si, voices in enumerate(voices_by_staff):
                m = part_measures[si][mi_local]
                meas_onset_x = []

                # 非重叠声道打包 + 防丢尾音保护：若某个声道末尾超出小节拍长，先压缩时值而非直接丢弃音符！
                lanes: list[list[tuple[Fraction, Fraction, dict]]] = []
                lane_ends: list[Fraction] = []
                for vi, vevs in enumerate(voices):
                    while len(lanes) <= vi:
                        lanes.append([])
                        lane_ends.append(Fraction(0, 1))
                    ev_items = sorted(
                        [(offsets[(si, vi, ei)], ei, ev) for ei, ev in enumerate(vevs)],
                        key=lambda t: t[0],
                    )
                    # 置信度引导的二进拍网超拍修复：优先缩减低置信度非三连音事件，严禁非二进比例压缩与静默删音
                    if clamp_limit is not None and ev_items:
                        qls = [_safe_ql(ev["dur"]) for _o, _ei, ev in ev_items]
                        total_ql = sum(qls, Fraction(0, 1))
                        if total_ql > clamp_limit:
                            def _step_down_dyadic(q: Fraction) -> Fraction | None:
                                # 附点去附点: 3/2 -> 1, 3/4 -> 1/2, 3/8 -> 1/4, 3/16 -> 1/8
                                for a, b in (
                                    (Fraction(3, 1), Fraction(2, 1)),
                                    (Fraction(3, 2), Fraction(1, 1)),
                                    (Fraction(3, 4), Fraction(1, 2)),
                                    (Fraction(3, 8), Fraction(1, 4)),
                                    (Fraction(3, 16), Fraction(1, 8)),
                                ):
                                    if q == a:
                                        return b
                                if q >= Fraction(1, 4):
                                    return q / 2
                                return None

                            for _ in range(len(qls) * 4):
                                if total_ql <= clamp_limit:
                                    break
                                cands = []
                                for idx_e, (_o, _ei, ev) in enumerate(ev_items):
                                    if ev.get("tuplet_group") is not None:
                                        continue
                                    nd = _step_down_dyadic(qls[idx_e])
                                    if nd is not None:
                                        rc = float(ev.get("rhythm_conf", 0.85))
                                        cands.append((rc, -float(qls[idx_e] - nd), idx_e, nd))
                                if not cands:
                                    break
                                cands.sort()
                                _, _, best_i, new_d = cands[0]
                                total_ql -= (qls[best_i] - new_d)
                                qls[best_i] = new_d

                            new_items = []
                            cur_f = Fraction(0, 1)
                            for idx_e, (_o, ei, ev) in enumerate(ev_items):
                                new_ql = qls[idx_e]
                                if cur_f + new_ql > clamp_limit:
                                    rem = clamp_limit - cur_f
                                    if rem >= Fraction(1, 16):
                                        new_ql = _safe_ql(float(rem))
                                        if new_ql > rem:
                                            new_ql = rem
                                    else:
                                        new_ql = Fraction(1, 16)
                                        cur_f = max(Fraction(0, 1), clamp_limit - new_ql)
                                new_items.append((cur_f, ei, {**ev, "dur": float(new_ql)}))
                                cur_f = min(clamp_limit, cur_f + new_ql)
                            ev_items = new_items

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
                    lane_ev_objs: list[tuple[dict, object]] = []
                    for off, ql, ev in (lanes[0] if lanes else []):
                        ev_c = {**ev, "dur": float(ql)}
                        obj = _make_m21_element(ev_c)
                        m.insert(off, obj)
                        lane_ev_objs.append((ev_c, obj))
                        if ev["kind"] == "chord":
                            ev_cy = float(np.mean([h["cy"] for h in ev["noteheads"]])) if ev.get("noteheads") else float(sys_st[si]["y_top"] + 2.0 * sys_st[si]["d_staff"])
                            sys_onset_map.append((ev["x"], si, g_meas_num, float(off), obj, ev_cy))
                            meas_onset_x.append((ev["x"], off))
                            total_notes += len(ev["pitches"])
                        if off + ql > max_end:
                            max_end = off + ql
                    if beam_polys and lane_ev_objs:
                        st_b = sys_st[si]
                        db = float(st_b["d_staff"])
                        mp_b = [
                            bp for bp in beam_polys
                            if float(bp["x2"]) >= mx1 - 0.6 * db and float(bp["x1"]) <= mx2 + 0.6 * db
                            and max(float(bp["y1"]), float(bp["y2"])) >= st_b["y_top"] - 6.0 * db
                            and min(float(bp["y1"]), float(bp["y2"])) <= st_b["y_bottom"] + 6.0 * db
                        ]
                        if mp_b:
                            from omr.beam_obb import apply_parallelogram_beams_to_events
                            apply_parallelogram_beams_to_events(lane_ev_objs, mp_b, db)
                    if lane_ev_objs and not _has_explicit_beams(m):
                        if beam_polys is not None:
                            m._delight_preserve_flags = True
                        else:
                            _b_evs = [ec for ec, _o in lane_ev_objs if ec.get("kind") == "chord" and float(ec["dur"]) < 1.0]
                            if _b_evs:
                                _n_fl = sum(1 for ec in _b_evs if ec.get("has_flag"))
                                _n_bm = sum(1 for ec in _b_evs if int(ec.get("beam_count", 0)) > 0)
                                if _n_bm == 0 and _n_fl >= max(1, int(math.ceil(0.5 * len(_b_evs)))):
                                    m._delight_preserve_flags = True
                    if lanes:
                        v_end = max(o + q for o, q, _e in lanes[0])
                        if any(not e.get("is_whole_rest") for _o, _q, e in lanes[0]) and v_end > 0:
                            voice_ends.append(float(v_end))
                else:
                    mp_b = []
                    db = float(sys_st[si]["d_staff"])
                    if beam_polys:
                        st_b = sys_st[si]
                        mp_b = [
                            bp for bp in beam_polys
                            if float(bp["x2"]) >= mx1 - 0.6 * db and float(bp["x1"]) <= mx2 + 0.6 * db
                            and max(float(bp["y1"]), float(bp["y2"])) >= st_b["y_top"] - 6.0 * db
                            and min(float(bp["y1"]), float(bp["y2"])) <= st_b["y_bottom"] + 6.0 * db
                        ]
                    for li, ln in enumerate(lanes):
                        v = m21stream.Voice(id=str(li + 1))
                        v_end = Fraction(0, 1)
                        v_has_non_whole_rest = False
                        lane_ev_objs = []
                        for off, ql, ev in ln:
                            ev_c = {**ev, "dur": float(ql)}
                            obj = _make_m21_element(ev_c)
                            v.insert(off, obj)
                            lane_ev_objs.append((ev_c, obj))
                            if ev["kind"] == "chord":
                                ev_cy = float(np.mean([h["cy"] for h in ev["noteheads"]])) if ev.get("noteheads") else float(sys_st[si]["y_top"] + 2.0 * sys_st[si]["d_staff"])
                                sys_onset_map.append((ev["x"], si, g_meas_num, float(off), obj, ev_cy))
                                meas_onset_x.append((ev["x"], off))
                                total_notes += len(ev["pitches"])
                            if not ev.get("is_whole_rest"):
                                v_has_non_whole_rest = True
                            if off + ql > v_end:
                                v_end = off + ql
                            if off + ql > max_end:
                                max_end = off + ql
                        if mp_b and lane_ev_objs:
                            from omr.beam_obb import apply_parallelogram_beams_to_events
                            apply_parallelogram_beams_to_events(lane_ev_objs, mp_b, db)
                        if lane_ev_objs and not _has_explicit_beams(v):
                            if beam_polys is not None:
                                v._delight_preserve_flags = True
                            else:
                                _b_evs = [ec for ec, _o in lane_ev_objs if ec.get("kind") == "chord" and float(ec["dur"]) < 1.0]
                                if _b_evs:
                                    _n_fl = sum(1 for ec in _b_evs if ec.get("has_flag"))
                                    _n_bm = sum(1 for ec in _b_evs if int(ec.get("beam_count", 0)) > 0)
                                    if _n_bm == 0 and _n_fl >= max(1, int(math.ceil(0.5 * len(_b_evs)))):
                                        v._delight_preserve_flags = True
                        if v_has_non_whole_rest and v_end > 0:
                            voice_ends.append(float(v_end))
                        m.insert(0, v)

                # 将装饰音按拍位分组挂靠：支持短倚音(slash=yes)/长倚音(slash=no)/复倚音连杠/后倚音
                grace_groups: dict[Fraction, list[tuple[float, m21pitch.Pitch, bool]]] = {}
                max_onset_x = max((t[0] for t in meas_onset_x), default=None)
                for gx, gp, is_slash in grace_by_staff[si]:
                    if max_onset_x is not None and gx > max_onset_x + 0.5 * sys_d:
                        # 后倚音：位于小节最后一个主音之后
                        goff = max_end if max_end > 0 else declared_ql
                    else:
                        right_cands = [t for t in meas_onset_x if t[0] >= gx - 0.3 * sys_d]
                        if right_cands:
                            goff = min(right_cands, key=lambda t: t[0] - gx)[1]
                        elif meas_onset_x:
                            goff = min(meas_onset_x, key=lambda t: abs(t[0] - gx))[1]
                        else:
                            goff = Fraction(0, 1)
                    grace_groups.setdefault(goff, []).append((gx, gp, is_slash))
                for goff, g_items in sorted(grace_groups.items(), key=lambda kv: kv[0]):
                    g_items.sort(key=lambda t: t[0])
                    if len(g_items) == 1:
                        _gx, gp, is_slash = g_items[0]
                        gn = m21note.Note(gp, type="eighth").getGrace()
                        gn.duration.slash = bool(is_slash)
                        m.insert(goff, gn)
                        total_notes += 1
                    else:
                        g_notes = []
                        for _gx, gp, _sl in g_items:
                            gn_i = m21note.Note(gp, type="16th").getGrace()
                            gn_i.duration.slash = False
                            g_notes.append(gn_i)
                        for gi, gn in enumerate(g_notes):
                            nb = m21beam.Beams()
                            btype = "start" if gi == 0 else ("stop" if gi == len(g_notes) - 1 else "continue")
                            nb.append(btype)
                            nb.append(btype)
                            gn.beams = nb
                            m.insert(goff, gn)
                            total_notes += 1

                # 将小节内真实谱号变化（高/低/C 谱号快切）正式写入 MusicXML，避免句末警告谱号与音符重叠！
                placed_clef_offs: list[float] = []
                for cx_cl, new_cl in clef_changes_by_staff[si]:
                    if new_cl == rendered_clef[si]:
                        continue
                    right_cl = [t for t in meas_onset_x if t[0] >= cx_cl - 0.5 * sys_d]
                    if right_cl:
                        coff = min(right_cl, key=lambda t: t[0] - cx_cl)[1]
                    elif meas_onset_x and cx_cl < meas_onset_x[0][0]:
                        coff = Fraction(0, 1)
                    else:
                        # 句末警告性换谱号：不插入当前小节末尾以免与尾音重叠，状态已由 part_state 带入下一小节！
                        part_state[si]["clef"] = new_cl
                        continue
                    if coff == 0 and any(isinstance(el, m21clef.Clef) and float(el.offset) == 0.0 for el in m):
                        continue
                    if any(abs(float(coff) - prev_c) <= 0.5 for prev_c in placed_clef_offs):
                        continue
                    m.insert(coff, make_m21_clef(new_cl))
                    placed_clef_offs.append(float(coff))
                    rendered_clef[si] = new_cl

            # 零漂移小节长度推进: 有显式拍号时第 1 小节允许弱起(< declared),后续严格推进 declared_ql!
            actual_ql = max_end if max_end > 0 else declared_ql
            if voice_ends:
                raw_measure_ends.append(float(np.median(voice_ends)))
            if has_explicit_ts:
                if eff_ql < declared_ql:
                    meas_durations.append(eff_ql)
                elif g_meas_num == 1 and Fraction(0, 1) < actual_ql < declared_ql:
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

            sy1_sys = min(float(s["y_top"]) for s in sys_st)
            sy2_sys = max(float(s["y_bottom"]) for s in sys_st)
            letter_boxes = _filter_dynamic_letter_boxes(sys_exprs, sy1_sys, sy2_sys, sys_d)
            dyn_glyphs = group_letter_dynamics(letter_boxes, {}, skip_nms=True)
            for g in dyn_glyphs:
                g_conf = float(g.get("conf", 1.0))
                if len(g["value"]) == 1 and g_conf < 0.32:
                    continue
                if len(g["value"]) >= 2 and g_conf < 0.18:
                    continue
                gx = g["x"] + 0.5 * g["w"]
                _, si, mn, off, _el, _cy = _snap_x(gx)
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

            # 跨类 hairpin NMS + 时域非重叠保护
            kept_hps = _dedup_hairpins(sys_exprs, sys_d)
            placed_hp_spans: list[tuple[tuple[int, float], tuple[int, float]]] = []

            for hp in kept_hps:
                if not hp_onsets:
                    continue
                _, _si1, mn1, off1, el1, _cy1 = min(hp_onsets, key=lambda t: abs(t[0] - hp["x1"]))
                _, _si2, mn2, off2, el2, _cy2 = min(hp_onsets, key=lambda t: abs(t[0] - hp["x2"]))
                if (mn1, off1) > (mn2, off2):
                    mn1, off1, el1, mn2, off2, el2 = mn2, off2, el2, mn1, off1, el1
                span_start, span_end = (mn1, float(off1)), (mn2, float(off2))
                if any(span_start < ex_end and ex_start < span_end for ex_start, ex_end in placed_hp_spans):
                    continue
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
                        placed_hp_spans.append((span_start, span_end))
                        total_hps += 1
                    else:
                        continue

            # 吸附本系统的延音踏板记号 (keyboardPedalPed / keyboardPedalUp)
            sys_onsets_by_part: list[list[tuple[float, int, float, object]]] = [[] for _ in range(n_parts)]
            for item_om in sys_onset_map:
                if item_om[1] < n_parts:
                    sys_onsets_by_part[item_om[1]].append((item_om[0], item_om[2], item_om[3], item_om[4]))
            total_pedals += _attach_pedals_for_system(parts, sys_exprs, sys_onsets_by_part, sys_d)

            # 收集本系统音符与延音/连音候选，待整页构建完成后统一解析（支持跨小节线 + 跨行/系统延音线 + 端点级 Slur 去重！）
            sys_x2_edge = max(s["x2"] for s in sys_st)
            for item_om in sys_onset_map:
                page_onset_map.append((sys_idx, item_om[0], item_om[1], item_om[2], item_om[3], item_om[4], item_om[5]))
            for td in sys_exprs:
                if td["cls"] in ("tie", "slur") and float(td.get("conf", 1.0)) >= 0.35:
                    best_ti = None
                    best_sc = 1e9
                    tx1, tx2, tcy = float(td["x1"]), float(td["x2"]), float(td["cy"])
                    for si_c in range(len(sys_st)):
                        dc = max(1.0, float(sys_st[si_c]["d_staff"]))
                        for h_c in staff_dets[si_c]:
                            if not h_c["cls"].startswith("notehead"):
                                continue
                            hcx, hcy = float(h_c["cx"]), float(h_c["cy"])
                            if tx1 - 1.5 * dc <= hcx <= tx2 + 1.5 * dc:
                                dy_n = abs(hcy - tcy)
                                if dy_n <= 5.5 * dc and dy_n / dc < best_sc:
                                    best_sc = dy_n / dc
                                    best_ti = si_c
                    si_t = best_ti if best_ti is not None else _nearest_staff_idx(tcy)
                    page_ties.append((sys_idx, td, si_t, sys_st[si_t]["d_staff"], sys_x2_edge))

        # 识别并应用特殊小节线 (final / double / repeat_start / repeat_end / repeat_both)
        sp_bars = _apply_system_special_barlines(
            dark, sys_st, kept_measures_x, part_measures, sys_d,
            sys_repeat_dots, sys_nh,
            hdr_end_x_first=hdr_end_x_first,
            opening_repeat_override=popped_opening_repeat,
        )
        total_special_barlines += len(sp_bars)
        measures_x_by_sys.append(list(kept_measures_x))
        hdr_end_x_by_sys.append(hdr_end_x_first)

        # 检测行末最后一小节右缘的预告性调号切换（若末尾窄格已更新过则不覆盖）
        if kept_measures_x:
            last_mx1, last_mx2 = kept_measures_x[-1]
            for si, st in enumerate(sys_st):
                if sys_trailing_ks_updated[si]:
                    continue
                c_ks, c_cancel = _detect_trailing_cautionary_key_change(
                    staff_dets[si], st, last_mx1, last_mx2, int(part_state[si]["key_sharps"]),
                )
                if c_ks is not None and c_ks != int(part_state[si]["key_sharps"]):
                    pending_next_sys_ks[si] = (c_ks, c_cancel)

        # 按精确全局拍位插入各小节(绝对保证所有 Part 同小节对齐零漂移!)
        for mi_local in range(len(meas_durations)):
            mdur = meas_durations[mi_local]
            for pi in range(n_parts):
                parts[pi].insert(global_beat, part_measures[pi][mi_local])
            global_beat += mdur
        score_meas_idx += len(meas_durations)

    # 整页级延音线与端点级连音线(Slur)去重解析：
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
                beam_polys=beam_polys,
                soft_beat_mode=soft_beat_mode,
            )

    score = m21stream.Score()
    for p in parts:
        score.insert(0, p)

    # 按真实检测到的括号/连线跨度构建 StaffGroup（绝不硬编码头两行为 Piano!）
    if n_parts >= 2 and sys_connector_spans:
        from collections import Counter as _Counter
        span_counts: _Counter[tuple[int, ...]] = _Counter()
        for sp_list in sys_connector_spans:
            for sp in set(sp_list):
                if all(0 <= idx < n_parts for idx in sp):
                    span_counts[sp] += 1
        min_sys_votes = max(1, int(math.ceil(0.5 * len(systems))))
        # 按跨度长度降序避免子跨度遮蔽，且同一声部组只添加一次 StaffGroup
        qual_spans = sorted(
            [sp for sp, cnt in span_counts.items() if cnt >= min_sys_votes],
            key=lambda sp: (-len(sp), sp[0]),
        )
        added_spans: set[tuple[int, ...]] = set()
        for sp in qual_spans:
            if sp in added_spans:
                continue
            try:
                if len(sp) == 2 and sp[1] == sp[0] + 1:
                    score.insert(0, m21layout.StaffGroup([parts[sp[0]], parts[sp[1]]], name="", symbol="brace"))
                elif len(sp) >= 3:
                    score.insert(0, m21layout.StaffGroup([parts[i] for i in sp], name="", symbol="bracket"))
                added_spans.add(sp)
            except Exception:
                pass

    # 先完成多声部安全连符杠，再做连音线/延音线方向判定与乐句符杠边界吸附!
    _apply_safe_beaming(score)

    # 整页级延音线与端点+方向感知连音线(Slur)去重解析：
    by_sys_staff: dict[tuple[int, int], list] = defaultdict(list)
    for rec_om in page_onset_map:
        if rec_om[5] is not None:
            by_sys_staff[(rec_om[0], rec_om[2])].append(rec_om)
    for key in by_sys_staff:
        by_sys_staff[key].sort(key=lambda it: it[1])

    slur_best_by_pair: dict[tuple[int, int, str], tuple[tuple[int, float], int, object, object, float, float]] = {}
    for s_idx, td, si_t, d_t, sys_x2_edge in page_ties:
        bbox_h = float(td["y2"]) - float(td["y1"])
        conf_v = float(td.get("conf", 1.0))
        if td["cls"] == "slur" and bbox_h < 0.15 * d_t and conf_v < 0.55:
            continue
        s_objs = by_sys_staff.get((s_idx, si_t), [])
        if not s_objs:
            continue
        tcy = float(td["cy"])
        left_cands = [it for it in s_objs if it[1] <= td["x1"] + 1.2 * d_t and td["x1"] - it[1] <= 4.5 * d_t]
        right_cands = [it for it in s_objs if it[1] >= td["x2"] - 1.2 * d_t and it[1] - td["x2"] <= 4.5 * d_t]
        if left_cands and right_cands:
            if td["cls"] == "tie":
                # Multi-voice shared-pitch tie search: prefer pairs sharing >=1 MIDI pitch
                best_pair = None
                best_cost = 1e18
                for lc in left_cands:
                    lp = {p.midi for p in (lc[5].pitches if isinstance(lc[5], m21chord.Chord) else [lc[5].pitch])}
                    for rc in right_cands:
                        if rc[5] is lc[5] or rc[1] <= lc[1]:
                            continue
                        rp = {p.midi for p in (rc[5].pitches if isinstance(rc[5], m21chord.Chord) else [rc[5].pitch])}
                        if not (lp & rp):
                            continue
                        cost_p = (
                            (abs(lc[1] - td["x1"]) + abs(rc[1] - td["x2"])) / d_t
                            + 0.25 * (abs(lc[6] - tcy) + abs(rc[6] - tcy)) / d_t
                        )
                        if cost_p < best_cost:
                            best_cost = cost_p
                            best_pair = (lc, rc)
                if best_pair is not None:
                    c1, c2 = best_pair
                else:
                    c1 = min(left_cands, key=lambda it: abs(it[1] - td["x1"]) / d_t + 0.18 * abs(it[6] - tcy) / d_t)
                    c2 = min(right_cands, key=lambda it: abs(it[1] - td["x2"]) / d_t + 0.18 * abs(it[6] - tcy) / d_t)
            else:
                c1 = min(left_cands, key=lambda it: abs(it[1] - td["x1"]) / d_t + 0.18 * abs(it[6] - tcy) / d_t)
                c2 = min(right_cands, key=lambda it: abs(it[1] - td["x2"]) / d_t + 0.18 * abs(it[6] - tcy) / d_t)
            if c2[1] <= c1[1] and c2[5] is c1[5]:
                continue
            if c2[1] < c1[1]:
                continue
        elif left_cands and td["x2"] >= sys_x2_edge - 3.0 * d_t:
            nxt_objs = by_sys_staff.get((s_idx + 1, si_t), [])
            if not nxt_objs:
                continue
            c1 = min(left_cands, key=lambda it: abs(it[1] - td["x1"]) / d_t + 0.18 * abs(it[6] - tcy) / d_t)
            c2 = nxt_objs[0]
        else:
            continue
        o1, o2 = c1[5], c2[5]
        if o1 is o2:
            continue
        p1 = {p.midi for p in (o1.pitches if isinstance(o1, m21chord.Chord) else [o1.pitch])}
        p2 = {p.midi for p in (o2.pitches if isinstance(o2, m21chord.Chord) else [o2.pitch])}
        shared = p1 & p2
        is_consec = (c1[0] == c2[0] and s_objs.index(c2) - s_objs.index(c1) == 1)
        is_tie = (td["cls"] == "tie") or (is_consec and bool(shared) and (td["x2"] - td["x1"]) <= 6.5 * d_t)
        placement = _infer_slur_placement(td, c1[6], c2[6])
        if is_tie:
            if shared:
                _tie_pair_objects(o1, o2, shared, placement=placement)
        elif td["cls"] == "slur" and si_t < len(parts):
            if c1[0] == c2[0]:
                i1, i2 = s_objs.index(c1), s_objs.index(c2)
                ni1, ni2 = _snap_phrase_slur_to_beam_boundaries(
                    i1, i2, td, s_objs, d_t, x_idx=1, mn_idx=3, obj_idx=5,
                )
                c1, c2 = s_objs[ni1], s_objs[ni2]
                o1, o2 = c1[5], c2[5]
                placement = _infer_slur_placement(td, c1[6], c2[6])
            pair_key = (id(o1), id(o2), placement)
            rank = (0 if bbox_h >= 0.40 * d_t else 1, -conf_v)
            prev = slur_best_by_pair.get(pair_key)
            if prev is None or rank < prev[0]:
                slur_best_by_pair[pair_key] = (rank, si_t, o1, o2, float(td["cy"]), d_t)

    slur_count = _emit_placement_aware_slurs(slur_best_by_pair, parts)
    _normalize_score_accidentals(score)

    diag = {
        "systems": len(systems),
        "parts": n_parts,
        "measures": score_meas_idx,
        "notes": total_notes,
        "dynamics": total_dyns,
        "hairpins": total_hps,
        "slurs": slur_count,
        "pedals": total_pedals,
        "special_barlines": total_special_barlines,
        "final_state": {
            "part_state": [dict(ps) for ps in part_state],
            "has_explicit_ts": bool(has_explicit_ts),
        },
        "raw_exprs_by_sys": [list(sys_expr_by_sys[si_e]) for si_e in range(len(systems))],
        "measures_x_by_sys": measures_x_by_sys,
        "hdr_end_x_by_sys": hdr_end_x_by_sys,
        "measure_eff_beats": measure_eff_beats,
        "beam_polys": list(beam_polys) if beam_polys else [],
        "has_beam_obb": (beam_polys is not None),
        "stems_by_sys": [
            [(float(s["cx"]), float(s["y1"]), float(s["y2"])) for s in sys_stems_by_sys[si_e]]
            for si_e in range(len(systems))
        ],
        "flags_by_sys": [
            [(float(f["cx"]), float(f["y1"]), float(f["y2"]), str(f["cls"])) for f in sys_flags_by_sys[si_e]]
            for si_e in range(len(systems))
        ],
        "beams_aabb_by_sys": [
            [(float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])) for b in sys_beams_by_sys[si_e]]
            for si_e in range(len(systems))
        ],
        "ottavas_by_sys": [
            [
                (si_o, float(ov["x1"]), float(ov["x2"]), 12 if float(ov["cy"]) < float(systems[si_e][si_o]["y_top"]) else -12)
                for si_o in range(len(systems[si_e]))
                for ov in staff_dets_by_sys[si_e][si_o]
                if ov["cls"] == "ottavaBracket"
            ]
            for si_e in range(len(systems))
        ],
        "systems_geom": [
            [{"y_top": s["y_top"], "y_bottom": s["y_bottom"], "x1": s["x1"], "x2": s["x2"], "d_staff": s["d_staff"]} for s in sst]
            for sst in systems
        ],
    }
    return score, diag


def _estimate_el_y(el, st_geom: dict, part_idx: int) -> float:
    """Estimate vertical y position of a music21 note/chord on a staff for voice-aware slur snapping."""
    yt = float(st_geom["y_top"])
    yb = float(st_geom["y_bottom"])
    d = max(1.0, float(st_geom["d_staff"]))
    mid_y = 0.5 * (yt + yb)
    try:
        ps = list(el.pitches) if isinstance(el, m21chord.Chord) else [el.pitch]
        med_midi = float(np.median([p.midi for p in ps]))
    except Exception:
        return mid_y
    ref_midi = 71.0 if part_idx == 0 else 50.0  # B4 treble / D3 bass
    # Rough diatonic offset: ~1.7 semitones per half-staff-space
    return mid_y - ((med_midi - ref_midi) / 1.7) * (0.5 * d)


def _infer_slur_placement(td: dict, y1: float, y2: float) -> str:
    """根据连音线垂直中心相对于起止音符头均值的上下位置判定 above / below。"""
    return "above" if float(td["cy"]) < 0.5 * (float(y1) + float(y2)) else "below"


def _snap_phrase_slur_to_beam_boundaries(
    idx1: int,
    idx2: int,
    td: dict,
    s_objs: list,
    d_t: float,
    x_idx: int = 1,
    mn_idx: int = 3,
    obj_idx: int = 5,
) -> tuple[int, int]:
    """将多音乐句连音线(>=3 音或跨度 >=3.8*d)对齐到所在连符杠组的首尾音符，避免从第 2 音开始/提前断开。"""
    if idx2 <= idx1:
        return idx1, idx2
    span_n = idx2 - idx1 + 1
    is_phrase = (span_n >= 3) or ((float(td["x2"]) - float(td["x1"])) >= 3.8 * d_t and span_n >= 2)
    if not is_phrase:
        return idx1, idx2

    o1 = s_objs[idx1][obj_idx]
    bl1 = getattr(getattr(o1, "beams", None), "beamsList", ())
    if bl1 and bl1[0].type in ("continue", "stop") and idx1 > 0:
        prev_it = s_objs[idx1 - 1]
        if prev_it[mn_idx] == s_objs[idx1][mn_idx] and prev_it[obj_idx].activeSite is o1.activeSite:
            bl_p = getattr(getattr(prev_it[obj_idx], "beams", None), "beamsList", ())
            if bl_p and bl_p[0].type == "start" and abs(float(prev_it[x_idx]) - float(td["x1"])) <= 2.6 * d_t:
                idx1 -= 1

    o2 = s_objs[idx2][obj_idx]
    bl2 = getattr(getattr(o2, "beams", None), "beamsList", ())
    if bl2 and bl2[0].type in ("start", "continue") and idx2 + 1 < len(s_objs):
        nxt_it = s_objs[idx2 + 1]
        if nxt_it[mn_idx] == s_objs[idx2][mn_idx] and nxt_it[obj_idx].activeSite is o2.activeSite:
            bl_n = getattr(getattr(nxt_it[obj_idx], "beams", None), "beamsList", ())
            if bl_n and bl_n[0].type == "stop" and abs(float(nxt_it[x_idx]) - float(td["x2"])) <= 2.6 * d_t:
                idx2 += 1

    return idx1, idx2


def _emit_placement_aware_slurs(
    slur_cands: dict[tuple[int, int, str], tuple[tuple[int, float], int, object, object, float, float]],
    parts: list,
) -> int:
    """按 (起止音符对, above/below) 输出连音线：双音/多音和弦允许上下同时各有一条连音线！"""
    by_pair: dict[tuple[int, int], dict[str, tuple[tuple[int, float], int, object, object, float, float]]] = defaultdict(dict)
    for (id1, id2, pl), val in slur_cands.items():
        by_pair[(id1, id2)][pl] = val

    emitted = 0
    for sides in by_pair.values():
        chosen: list[tuple[str, tuple]] = []
        if "above" in sides and "below" in sides:
            v_up = sides["above"]
            v_dn = sides["below"]
            o1, o2 = v_up[2], v_up[3]
            d_t = max(1.0, float(v_up[5]))
            is_chord_pair = isinstance(o1, m21chord.Chord) or isinstance(o2, m21chord.Chord)
            if is_chord_pair and abs(float(v_dn[4]) - float(v_up[4])) >= 1.1 * d_t:
                chosen = [("above", v_up), ("below", v_dn)]
            else:
                chosen = [("above", v_up)] if v_up[0] <= v_dn[0] else [("below", v_dn)]
        else:
            pl, val = next(iter(sides.items()))
            chosen = [(pl, val)]

        for pl, (_rank, si_sl, el1, el2, _cy, _dt) in chosen:
            try:
                sl = m21spanner.Slur([el1, el2])
                sl.placement = pl
                parts[si_sl].insert(0, sl)
                emitted += 1
            except Exception:
                pass
    return emitted


def reattach_expressions_after_swap(
    score: m21stream.Score,
    diag: dict,
    swapped_keys: set[tuple[int, int]] | None = None,
) -> tuple[int, int, int]:
    """在 Hybrid 用 v2 小节替换 v1 小节后，将渐强/渐弱、踏板与方向+乐句边界感知 Slur 重新安全绑定到新音符上！"""
    from omr.beam_obb import _cluster_stem_anchors, apply_parallelogram_beams_to_swapped_measure

    raw_by_sys = diag.get("raw_exprs_by_sys") or []
    sys_geom = diag.get("systems_geom") or []
    measures_x_by_sys = diag.get("measures_x_by_sys") or []
    hdr_end_x_by_sys = diag.get("hdr_end_x_by_sys") or []
    bpolys_all = diag.get("beam_polys") or []
    stems_by_sys = diag.get("stems_by_sys") or []
    flags_by_sys = diag.get("flags_by_sys") or []
    beams_aabb_by_sys = diag.get("beams_aabb_by_sys") or []
    ottavas_by_sys = diag.get("ottavas_by_sys") or []
    parts = list(score.parts)
    if not raw_by_sys or not sys_geom or not parts:
        return 0, 0, 0

    # 清空旧的失效 spanner (防止指向已被替换删除的 v1 Note!)
    for p in parts:
        for sp in list(p.getElementsByClass((m21dyn.DynamicWedge, m21spanner.Slur, m21expr.PedalMark))):
            p.remove(sp)

    # 按系统序号拆分小节列表 (依据 SystemLayout 标记，无则全归系统 0)
    p0_ms = list(parts[0].getElementsByClass(m21stream.Measure))
    sys_meas_nums: list[list[int]] = [[]]
    for idx_m, m in enumerate(p0_ms):
        if idx_m > 0 and any(isinstance(el, m21layout.SystemLayout) and el.isNew for el in m):
            sys_meas_nums.append([])
        sys_meas_nums[-1].append(int(m.number))

    new_hps = 0
    new_slurs = 0
    new_pedals = 0
    for s_idx, exprs in enumerate(raw_by_sys):
        if s_idx >= len(sys_geom) or s_idx >= len(sys_meas_nums):
            break
        mnums = sys_meas_nums[s_idx]
        if not mnums:
            continue
        sst = sys_geom[s_idx]
        sys_d = float(np.median([s["d_staff"] for s in sst]))
        sys_x1 = min(float(s["x1"]) for s in sst)
        sys_x2 = max(float(s["x2"]) for s in sst)
        span_w = max(1.0, sys_x2 - sys_x1)

        real_mx = measures_x_by_sys[s_idx] if s_idx < len(measures_x_by_sys) else None
        real_hdr = hdr_end_x_by_sys[s_idx] if s_idx < len(hdr_end_x_by_sys) else None
        sys_stems = stems_by_sys[s_idx] if s_idx < len(stems_by_sys) else None
        sys_fls = flags_by_sys[s_idx] if s_idx < len(flags_by_sys) else []
        sys_bms_aabb = beams_aabb_by_sys[s_idx] if s_idx < len(beams_aabb_by_sys) else []

        # 建立本系统各 Part 的 (est_x, meas_num, offset, el, est_y) 映射（优先对齐真实符干 x 锚点！）
        part_onsets: list[list[tuple[float, int, float, object, float]]] = [[] for _ in parts]
        for pi, p in enumerate(parts):
            st_g = sst[min(pi, len(sst) - 1)]
            d_g = max(4.0, float(st_g["d_staff"]))
            yt_g, yb_g = float(st_g["y_top"]), float(st_g["y_bottom"])
            m_by_num = {int(m.number): m for m in p.getElementsByClass(m21stream.Measure)}
            for loc_i, mn in enumerate(mnums):
                m_obj = m_by_num.get(mn)
                if m_obj is None:
                    continue
                if real_mx and loc_i < len(real_mx):
                    mx1, mx2 = float(real_mx[loc_i][0]), float(real_mx[loc_i][1])
                else:
                    mx1 = sys_x1 + span_w * (loc_i / float(len(mnums)))
                    mx2 = sys_x1 + span_w * ((loc_i + 1) / float(len(mnums)))
                if loc_i == 0 and real_hdr is not None and mx1 < float(real_hdr) < mx2 - 1.5 * sys_d:
                    mx_content_1 = float(real_hdr) + 1.0 * sys_d
                else:
                    mx_content_1 = mx1 + 0.6 * sys_d if (mx2 - mx1) > 2.5 * sys_d else mx1
                mx_content_2 = max(mx_content_1 + 1.0, mx2 - 0.6 * sys_d)
                m_dur = max(0.25, float(m_obj.quarterLength) or 4.0)
                stem_anchors = _cluster_stem_anchors(sys_stems, mx1, mx2, yt_g, yb_g, d_g) if sys_stems else []
                streams = list(m_obj.voices) if m_obj.voices else [m_obj]
                for st_obj in streams:
                    st_notes = sorted([el for el in st_obj.notes if not el.duration.isGrace], key=lambda el: float(el.offset))
                    if stem_anchors and len(st_notes) == len(stem_anchors):
                        for el, (sx, _sy1, _sy2) in zip(st_notes, stem_anchors):
                            ey = _estimate_el_y(el, st_g, pi)
                            part_onsets[pi].append((sx, mn, float(el.offset), el, ey))
                    else:
                        nxt_idx = 0
                        tol_x = max(2.2 * d_g, 0.22 * (mx_content_2 - mx_content_1))
                        for el in st_notes:
                            x_est = mx_content_1 + (mx_content_2 - mx_content_1) * min(1.0, float(el.offset) / m_dur)
                            ex = x_est
                            if stem_anchors and nxt_idx < len(stem_anchors):
                                best_j = None
                                best_dist = tol_x + 1e-6
                                for j in range(nxt_idx, len(stem_anchors)):
                                    dist = abs(stem_anchors[j][0] - x_est)
                                    if dist <= tol_x and dist < best_dist:
                                        best_dist = dist
                                        best_j = j
                                if best_j is not None:
                                    ex = stem_anchors[best_j][0]
                                    nxt_idx = best_j + 1
                            ey = _estimate_el_y(el, st_g, pi)
                            part_onsets[pi].append((ex, mn, float(el.offset), el, ey))
            part_onsets[pi].sort(key=lambda t: (t[1], t[2], t[0]))

        # 0. 为 Hybrid 替换小节应用 8va/8vb (ottavaBracket) 八度移位，严保等音拼写不变!
        if swapped_keys and s_idx < len(ottavas_by_sys) and ottavas_by_sys[s_idx]:
            for pi in range(len(parts)):
                d_g = max(4.0, float(sst[min(pi, len(sst) - 1)]["d_staff"]))
                part_otts = [(ox1, ox2, sh) for so, ox1, ox2, sh in ottavas_by_sys[s_idx] if so == pi]
                if not part_otts:
                    continue
                transposed_ids: set[int] = set()
                for ex, mn, _off, el, _ey in part_onsets[pi]:
                    if (pi, mn) not in swapped_keys or id(el) in transposed_ids:
                        continue
                    for ox1, ox2, sh in part_otts:
                        if ox1 - 0.5 * d_g <= ex <= ox2 + 0.5 * d_g:
                            delta_oct = 1 if sh > 0 else -1
                            for p_obj in (el.pitches if isinstance(el, m21chord.Chord) else [el.pitch]):
                                p_obj.octave = max(0, min(9, int(p_obj.octave) + delta_oct))
                            transposed_ids.add(id(el))
                            break

        # 1. 重新绑定 hairpins (去重 + 非重叠 + 允许落到最近 Part)
        kept_hps = _dedup_hairpins(exprs, sys_d)
        placed_spans: list[tuple[int, tuple[int, float], tuple[int, float]]] = []
        for hp in kept_hps:
            si_hp = min(
                range(min(len(sst), len(parts))),
                key=lambda i: 0.0 if sst[i]["y_top"] <= hp["cy"] <= sst[i]["y_bottom"]
                else min(abs(hp["cy"] - sst[i]["y_top"]), abs(hp["cy"] - sst[i]["y_bottom"])),
            )
            onsets = part_onsets[si_hp] or part_onsets[0]
            target_pi = si_hp if part_onsets[si_hp] else 0
            if len(onsets) < 2:
                continue
            _, mn1, off1, el1, _ey1 = min(onsets, key=lambda t: abs(t[0] - float(hp["x1"])))
            _, mn2, off2, el2, _ey2 = min(onsets, key=lambda t: abs(t[0] - float(hp["x2"])))
            if (mn1, off1) > (mn2, off2):
                mn1, off1, el1, mn2, off2, el2 = mn2, off2, el2, mn1, off1, el1
            if el1 is el2 or (mn1 == mn2 and off1 >= off2):
                continue
            sp_s, sp_e = (mn1, off1), (mn2, off2)
            if any(pi_e == target_pi and sp_s < ex_e and ex_s < sp_e for pi_e, ex_s, ex_e in placed_spans):
                continue
            w_cls = m21dyn.Crescendo if "Cresc" in hp["cls"] else m21dyn.Diminuendo
            try:
                parts[target_pi].insert(0, w_cls([el1, el2]))
                placed_spans.append((target_pi, sp_s, sp_e))
                new_hps += 1
            except Exception:
                pass

        # 2. 重新绑定延音踏板记号 (`Ped.` / `*`)
        onsets_4 = [[(t[0], t[1], t[2], t[3]) for t in po] for po in part_onsets]
        new_pedals += _attach_pedals_for_system(parts, exprs, onsets_4, sys_d)

        # 3. 先恢复平行四边形 Beam-OBB 符杠与独立符尾标记，并执行多声部安全连符杠，
        #    确保后续连音线乐句边界吸附能看见最终符杠！
        has_beam_obb = bool(diag.get("has_beam_obb", False))
        if has_beam_obb or bpolys_all or sys_fls:
            for pi, p in enumerate(parts):
                st_g = sst[min(pi, len(sst) - 1)]
                d_g = max(4.0, float(st_g["d_staff"]))
                yt_g, yb_g = float(st_g["y_top"]), float(st_g["y_bottom"])
                m_by_num = {int(m.number): m for m in p.getElementsByClass(m21stream.Measure)}
                for loc_i, mn in enumerate(mnums):
                    m_obj = m_by_num.get(mn)
                    if m_obj is None:
                        continue
                    streams_chk = list(m_obj.voices) if m_obj.voices else [m_obj]
                    if all(_has_explicit_beams(st_chk) for st_chk in streams_chk):
                        continue
                    if real_mx and loc_i < len(real_mx):
                        b_mx1, b_mx2 = float(real_mx[loc_i][0]), float(real_mx[loc_i][1])
                    else:
                        b_mx1 = sys_x1 + span_w * (loc_i / float(len(mnums)))
                        b_mx2 = sys_x1 + span_w * ((loc_i + 1) / float(len(mnums)))
                    applied_cnt = 0
                    if bpolys_all:
                        applied_cnt = apply_parallelogram_beams_to_swapped_measure(
                            m_obj, b_mx1, b_mx2, st_g, bpolys_all,
                            hdr_end_x=real_hdr if loc_i == 0 else None,
                            local_stems=sys_stems,
                        )
                    if has_beam_obb and applied_cnt == 0:
                        for st_chk in streams_chk:
                            if not _has_explicit_beams(st_chk):
                                st_chk._delight_preserve_flags = True
                    elif applied_cnt == 0 and sys_fls:
                        n_loc_fl = sum(
                            1 for fx, fy1, fy2, _fc in sys_fls
                            if b_mx1 - 0.5 * d_g <= float(fx) <= b_mx2 + 0.5 * d_g
                            and float(fy2) >= yt_g - 5.0 * d_g
                            and float(fy1) <= yb_g + 5.0 * d_g
                        )
                        n_loc_bm = sum(
                            1 for bx1, by1, bx2, by2 in sys_bms_aabb
                            if float(bx2) >= b_mx1 - 0.5 * d_g and float(bx1) <= b_mx2 + 0.5 * d_g
                            and float(by2) >= yt_g - 5.0 * d_g and float(by1) <= yb_g + 5.0 * d_g
                        )
                        if bpolys_all or n_loc_bm == 0:
                            for st_chk in streams_chk:
                                if _has_explicit_beams(st_chk):
                                    continue
                                n_bmbl = sum(
                                    1 for el in st_chk.notes
                                    if not el.duration.isGrace and float(el.duration.quarterLength) < 1.0
                                )
                                if n_bmbl >= 1 and n_loc_fl >= max(2, int(math.ceil(0.5 * n_bmbl))):
                                    st_chk._delight_preserve_flags = True
        _apply_safe_beaming(score)

        # 4. 端点+方向+乐句符杠边界感知 Slur 绑定（允许和弦上下双侧共存！）
        slur_best_by_pair: dict[tuple[int, int, str], tuple[tuple[int, float], int, object, object, float, float]] = {}
        for td in exprs:
            if td["cls"] != "slur" or float(td.get("conf", 1.0)) < 0.35:
                continue
            bbox_h = float(td["y2"]) - float(td["y1"])
            conf_v = float(td.get("conf", 1.0))
            if bbox_h < 0.15 * sys_d and conf_v < 0.55:
                continue
            tcy = float(td["cy"])
            si_sl = min(
                range(min(len(sst), len(parts))),
                key=lambda i: 0.0 if sst[i]["y_top"] <= tcy <= sst[i]["y_bottom"]
                else min(abs(tcy - sst[i]["y_top"]), abs(tcy - sst[i]["y_bottom"])),
            )
            onsets = part_onsets[si_sl]
            if len(onsets) < 2:
                continue
            idx1 = min(
                range(len(onsets)),
                key=lambda k: abs(onsets[k][0] - float(td["x1"])) / sys_d + 0.18 * abs(onsets[k][4] - tcy) / sys_d,
            )
            idx2 = min(
                range(len(onsets)),
                key=lambda k: abs(onsets[k][0] - float(td["x2"])) / sys_d + 0.18 * abs(onsets[k][4] - tcy) / sys_d,
            )
            if (onsets[idx1][1], onsets[idx1][2]) > (onsets[idx2][1], onsets[idx2][2]):
                idx1, idx2 = idx2, idx1
            if onsets[idx1][3] is onsets[idx2][3] or (onsets[idx1][1] == onsets[idx2][1] and onsets[idx1][2] >= onsets[idx2][2]):
                continue
            idx1, idx2 = _snap_phrase_slur_to_beam_boundaries(
                idx1, idx2, td, onsets, sys_d, x_idx=0, mn_idx=1, obj_idx=3,
            )
            el1, el2 = onsets[idx1][3], onsets[idx2][3]
            placement = _infer_slur_placement(td, onsets[idx1][4], onsets[idx2][4])
            pair_key = (id(el1), id(el2), placement)
            rank = (0 if bbox_h >= 0.40 * sys_d else 1, -conf_v)
            prev = slur_best_by_pair.get(pair_key)
            if prev is None or rank < prev[0]:
                slur_best_by_pair[pair_key] = (rank, si_sl, el1, el2, tcy, sys_d)

        new_slurs += _emit_placement_aware_slurs(slur_best_by_pair, parts)

        # 5. 保守回补被 v2.5 替换小节丢失的高置信度同音延音线 (`tie`, conf >= 0.45)
        for td in exprs:
            if td["cls"] != "tie" or float(td.get("conf", 1.0)) < 0.45:
                continue
            tcy = float(td["cy"])
            si_t = min(
                range(min(len(sst), len(parts))),
                key=lambda i: 0.0 if sst[i]["y_top"] <= tcy <= sst[i]["y_bottom"]
                else min(abs(tcy - sst[i]["y_top"]), abs(tcy - sst[i]["y_bottom"])),
            )
            onsets = part_onsets[si_t]
            if len(onsets) < 2:
                continue
            lcands = [it for it in onsets if it[0] <= float(td["x1"]) + 1.2 * sys_d and float(td["x1"]) - it[0] <= 4.5 * sys_d]
            rcands = [it for it in onsets if it[0] >= float(td["x2"]) - 1.2 * sys_d and it[0] - float(td["x2"]) <= 4.5 * sys_d]
            if not lcands or not rcands:
                continue
            best_tp = None
            best_tc = 1e18
            for lc in lcands:
                lp = {p.midi for p in (lc[3].pitches if isinstance(lc[3], m21chord.Chord) else [lc[3].pitch])}
                for rc in rcands:
                    if rc[3] is lc[3] or rc[0] <= lc[0]:
                        continue
                    rp = {p.midi for p in (rc[3].pitches if isinstance(rc[3], m21chord.Chord) else [rc[3].pitch])}
                    sh_p = lp & rp
                    if not sh_p:
                        continue
                    if swapped_keys and (si_t, lc[1]) not in swapped_keys and (si_t, rc[1]) not in swapped_keys:
                        continue
                    tc = (
                        (abs(lc[0] - float(td["x1"])) + abs(rc[0] - float(td["x2"]))) / sys_d
                        + 0.25 * (abs(lc[4] - tcy) + abs(rc[4] - tcy)) / sys_d
                    )
                    if tc < best_tc:
                        best_tc = tc
                        best_tp = (lc, rc, sh_p)
            if best_tp is None:
                continue
            lc, rc, sh_p = best_tp
            o1, o2 = lc[3], rc[3]

            def _has_tie_for_midi(obj, midis: set[int]) -> bool:
                if isinstance(obj, m21chord.Chord):
                    return any(n.pitch.midi in midis and n.tie is not None for n in obj.notes)
                return obj.pitch.midi in midis and obj.tie is not None

            if _has_tie_for_midi(o1, sh_p) or _has_tie_for_midi(o2, sh_p):
                continue
            placement = _infer_slur_placement(td, lc[4], rc[4])
            _tie_pair_objects(o1, o2, sh_p, placement=placement)

    return new_hps, new_slurs, new_pedals


def _normalize_score_accidentals(score) -> None:
    """全谱渲染前按调号+小节内有效状态+延音线规则严格规范化变音记号 displayStatus。

    - 符合当前调号、本小节前序已标临时记号、或为跨拍/跨小节延音线延续的音符：
      保留真实 `<alter>` 供 MIDI 与评测使用，但严格抑制冗余 `<accidental>` 显示；
    - 真正偏离当前调号或本小节前序状态的音符：显式输出 `sharp / flat / natural` 等 `<accidental>`。
    """
    for part in score.parts:
        cur_ks = 0
        kmap = _key_alter_map(0)
        for m in part.getElementsByClass(m21stream.Measure):
            ks_el = next(iter(m.getElementsByClass(m21key.KeySignature)), None)
            if ks_el is not None:
                cur_ks = int(ks_el.sharps)
                kmap = _key_alter_map(cur_ks)

            items = []
            streams = list(m.voices) if m.voices else [m]
            for vi, st in enumerate(streams):
                for el in st.notes:
                    items.append((round(float(el.offset), 4), 0 if el.duration.isGrace else 1, vi, el))
            items.sort(key=lambda t: (t[0], t[1], t[2]))

            meas_active: dict[tuple[str, int], float] = {}
            for _off, _gr, _vi, el in items:
                notes_list = list(el.notes) if isinstance(el, m21chord.Chord) else [el]
                for n in notes_list:
                    p = n.pitch
                    alt = float(p.accidental.alter) if p.accidental is not None else 0.0
                    key_so = (p.step, p.octave)
                    key_alt = kmap.get(p.step, 0.0)
                    prev_alt = meas_active.get(key_so, key_alt)
                    is_tie_cont = (n.tie is not None and n.tie.type in ("stop", "continue"))
                    if is_tie_cont or abs(alt - prev_alt) < 1e-6:
                        if abs(alt) < 1e-6:
                            p.accidental = None
                        else:
                            if p.accidental is None:
                                p.accidental = m21pitch.Accidental(alt)
                            p.accidental.displayStatus = False
                        # 跨小节线延音不自动改写本小节状态，确保同小节后续非延音同音仍按规标出临时记号
                        if not (is_tie_cont and key_so not in meas_active and abs(alt - key_alt) >= 1e-6):
                            meas_active[key_so] = alt
                    else:
                        if abs(alt) < 1e-6:
                            acc = m21pitch.Accidental("natural")
                        else:
                            acc = m21pitch.Accidental(alt)
                        acc.displayStatus = True
                        p.accidental = acc
                        meas_active[key_so] = alt


def _has_explicit_beams(container) -> bool:
    for el in container.notes:
        b = getattr(el, "beams", None)
        if b is not None and len(getattr(b, "beamsList", ())) > 0:
            return True
    return False


def _assign_balanced_beams_to_run(run: list) -> None:
    """为一段连续可连杠音符按时值层级写入平衡的 start/continue/stop/partial 符杠标签。"""
    from omr.beam_obb import _max_beam_levels_for_ql

    if len(run) < 2:
        for el in run:
            el.beams = m21beam.Beams()
        return
    lvs = [_max_beam_levels_for_ql(float(el.duration.quarterLength)) for el in run]
    max_lv = max(lvs)
    if max_lv < 1:
        return
    tags_per_note: list[list[tuple[str, str | None]]] = [[] for _ in run]
    for lv in range(1, max_lv + 1):
        has_lv = [lv <= ml for ml in lvs]
        i = 0
        while i < len(run):
            if not has_lv[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(run) and has_lv[j + 1]:
                j += 1
            if i == j:
                hdir = "left" if (i > 0 and i == len(run) - 1) or (i > 0 and lvs[i - 1] >= lvs[i + 1]) else "right"
                tags_per_note[i].append(("partial", hdir))
            else:
                for k in range(i, j + 1):
                    if k == i:
                        tags_per_note[k].append(("start", None))
                    elif k == j:
                        tags_per_note[k].append(("stop", None))
                    else:
                        tags_per_note[k].append(("continue", None))
            i = j + 1
    for el, tlist in zip(run, tags_per_note):
        if not tlist:
            continue
        nb = m21beam.Beams()
        for bt, bd in tlist:
            if bt == "partial":
                nb.append("partial", bd or "right")
            else:
                nb.append(bt)
        el.beams = nb


def _break_beams_on_opposite_stems(container) -> None:
    """在回退按拍号连杠后，若同组内出现相反显式符干朝向(up vs down)，绝不强改朝向或硬连假符杠，而是按方向拆开。"""
    notes_seq = sorted(
        [el for el in container.notes if not el.duration.isGrace],
        key=lambda el: float(el.offset),
    )
    groups: list[list] = []
    cur_grp: list = []
    for el in notes_seq:
        b = getattr(el, "beams", None)
        bl = getattr(b, "beamsList", ()) if b is not None else ()
        if not bl:
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = []
            continue
        t0 = bl[0].type
        if t0 == "start":
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = [el]
        elif t0 == "continue":
            if cur_grp:
                cur_grp.append(el)
            else:
                cur_grp = [el]
        elif t0 == "stop":
            if cur_grp:
                cur_grp.append(el)
                if len(cur_grp) >= 2:
                    groups.append(cur_grp)
                cur_grp = []
        else:
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = []
    if len(cur_grp) >= 2:
        groups.append(cur_grp)

    for grp in groups:
        exp_dirs = {
            getattr(el, "stemDirection", None)
            for el in grp
            if getattr(el, "stemDirection", None) in ("up", "down")
        }
        if not ("up" in exp_dirs and "down" in exp_dirs):
            continue
        sub_runs: list[list] = []
        cur_sub: list = []
        last_dir: str | None = None
        for el in grp:
            d_el = getattr(el, "stemDirection", None)
            ed = d_el if d_el in ("up", "down") else None
            if cur_sub and ed is not None and last_dir is not None and ed != last_dir:
                sub_runs.append(cur_sub)
                cur_sub = [el]
                last_dir = ed
            else:
                cur_sub.append(el)
                if ed is not None:
                    last_dir = ed
        if cur_sub:
            sub_runs.append(cur_sub)
        for sub in sub_runs:
            _assign_balanced_beams_to_run(sub)


def _harmonize_beam_group_stems(container, default_dir: str | None = None) -> None:
    """仅为未指定朝向(unspecified/None)的音符补齐符干方向，严禁覆盖任何已有显式 up/down 朝向！"""
    notes_seq = sorted(
        [el for el in container.notes if not el.duration.isGrace],
        key=lambda el: float(el.offset),
    )
    groups: list[list] = []
    cur_grp: list = []
    for el in notes_seq:
        b = getattr(el, "beams", None)
        bl = getattr(b, "beamsList", ()) if b is not None else ()
        if not bl:
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = []
            continue
        t0 = bl[0].type
        if t0 == "start":
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = [el]
        elif t0 == "continue":
            if cur_grp:
                cur_grp.append(el)
            else:
                cur_grp = [el]
        elif t0 == "stop":
            if cur_grp:
                cur_grp.append(el)
                if len(cur_grp) >= 2:
                    groups.append(cur_grp)
                cur_grp = []
        else:
            if len(cur_grp) >= 2:
                groups.append(cur_grp)
            cur_grp = []
    if len(cur_grp) >= 2:
        groups.append(cur_grp)

    for grp in groups:
        if default_dir in ("up", "down"):
            target_dir = default_dir
        else:
            n_up = sum(1 for el in grp if getattr(el, "stemDirection", None) == "up")
            n_dn = sum(1 for el in grp if getattr(el, "stemDirection", None) == "down")
            if n_up > 0 and n_dn == 0:
                target_dir = "up"
            elif n_dn > 0 and n_up == 0:
                target_dir = "down"
            else:
                continue
        for el in grp:
            if getattr(el, "stemDirection", None) in (None, "", "unspecified"):
                el.stemDirection = target_dir


def _beam_container_with_ts(container, cur_ts: m21meter.TimeSignature, measure_start_offset: float = 0.0) -> bool:
    """使用拍号 TimeSignature.getBeams 对单声部或 Voice 容器做间隙填充后安全连符杠。"""
    raw_els = sorted(
        [el for el in container.notesAndRests if not el.duration.isGrace],
        key=lambda e: float(e.offset),
    )
    beamable_cnt = sum(1 for el in raw_els if not el.isRest and float(el.duration.quarterLength) < 1.0)
    if beamable_cnt < 2:
        return True

    seq_els = []
    is_real: list[bool] = []
    cur_off = 0.0
    for el in raw_els:
        el_off = float(el.offset)
        if el_off > cur_off + 1e-4:
            gap = el_off - cur_off
            seq_els.append(m21note.Rest(quarterLength=_safe_ql(gap)))
            is_real.append(False)
            cur_off = el_off
        seq_els.append(el)
        is_real.append(True)
        cur_off = max(cur_off, el_off + float(el.duration.quarterLength))

    try:
        blist = cur_ts.getBeams(seq_els, measureStartOffset=measure_start_offset)
    except Exception:
        return False
    for el, real_flag, b in zip(seq_els, is_real, blist):
        if real_flag and not el.isRest and b is not None and len(getattr(b, "beamsList", ())) > 0:
            el.beams = b
    return True


def _fallback_beat_beams(container, cur_ts: m21meter.TimeSignature, measure_start_offset: float = 0.0) -> None:
    """当不规则/残缺小节导致 TimeSignature.getBeams 失败时，按拍桶连续音符做安全平衡连符杠。"""
    from omr.beam_obb import _max_beam_levels_for_ql

    if cur_ts.denominator == 8 and cur_ts.numerator in (6, 9, 12):
        beat_span = 1.5
    elif cur_ts.denominator == 8:
        beat_span = 0.5
    else:
        beat_span = 1.0

    raw_els = sorted(
        [el for el in container.notesAndRests if not el.duration.isGrace],
        key=lambda e: float(e.offset),
    )
    runs: list[list] = []
    cur_run: list = []
    cur_bucket: int | None = None
    prev_end: float | None = None

    for el in raw_els:
        ql = float(el.duration.quarterLength)
        off = float(el.offset)
        if el.isRest or ql >= 1.0:
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = []
            cur_bucket = None
            prev_end = off + ql
            continue
        bucket = int(math.floor((off + measure_start_offset + 1e-5) / beat_span))
        contiguous = (prev_end is not None and abs(off - prev_end) <= 0.02)
        if cur_run and bucket == cur_bucket and contiguous:
            cur_run.append(el)
        else:
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = [el]
            cur_bucket = bucket
        prev_end = off + ql
    if len(cur_run) >= 2:
        runs.append(cur_run)

    for run in runs:
        _assign_balanced_beams_to_run(run)


def _apply_safe_beaming(score) -> None:
    """DelightOMR 多声部安全连符杠引擎：
    - 修复 music21 Voice.makeBeams() 必然抛出 StreamException 导致多声部全成独立符尾的 bug；
    - 严格保留 Beam-OBB 1:1 原谱符杠；
    - 严格保留视觉确认的纯独立符尾乐句 (`_delight_preserve_flags=True`)；
    - 统一每个符杠组内符干朝向，确保 Verovio 渲染平直符杠与准确符干长度；
    - 置位 `streamStatus.beams = True` 阻止 music21 export 时强行覆盖自动连杠。
    """
    for part in score.parts:
        cur_ts = m21meter.TimeSignature("4/4")
        for m in part.getElementsByClass(m21stream.Measure):
            ts_here = next(iter(m.getElementsByClass(m21meter.TimeSignature)), None)
            if ts_here is not None:
                cur_ts = ts_here
            pad_left = float(getattr(m, "paddingLeft", 0.0) or 0.0)
            containers = list(m.voices) if m.voices else [m]
            is_multi_voice = len(containers) >= 2
            for ci, container in enumerate(containers):
                def_dir = ("up" if ci == 0 else "down") if is_multi_voice else None
                if _has_explicit_beams(container):
                    _harmonize_beam_group_stems(container, default_dir=def_dir)
                    continue
                if getattr(container, "_delight_preserve_flags", False):
                    for el in container.notes:
                        if not el.duration.isGrace:
                            el.beams = m21beam.Beams()
                    continue
                ok = _beam_container_with_ts(container, cur_ts, measure_start_offset=pad_left)
                if not ok:
                    _fallback_beat_beams(container, cur_ts, measure_start_offset=pad_left)
                _break_beams_on_opposite_stems(container)
                _harmonize_beam_group_stems(container, default_dir=def_dir)
            m.streamStatus.beams = True
        part.streamStatus.beams = True
    score.streamStatus.beams = True


def _inject_musicxml_key_cancels(score, xml_path: Path) -> None:
    """将检测到的取消还原调号标记 (`_delight_cancel_fifths`) 写入 MusicXML `<key><cancel>`，位于 `<fifths>` 之前。"""
    import xml.etree.ElementTree as ET

    cancel_map: dict[tuple[int, str], int] = {}
    for pi, part in enumerate(score.parts):
        for m in part.getElementsByClass(m21stream.Measure):
            ks_el = next(iter(m.getElementsByClass(m21key.KeySignature)), None)
            if ks_el is None:
                continue
            cf = getattr(ks_el, "_delight_cancel_fifths", None)
            if cf is not None and int(cf) != 0:
                cancel_map[(pi, str(m.number))] = int(cf)
    if not cancel_map:
        return

    raw = xml_path.read_text(encoding="utf-8")
    idx_root = raw.find("<score-partwise")
    if idx_root < 0:
        return
    prolog = raw[:idx_root]
    body = raw[idx_root:]
    root = ET.fromstring(body)
    changed = False
    for pi, part_el in enumerate(root.findall("part")):
        for m_el in part_el.findall("measure"):
            m_num = str(m_el.attrib.get("number", ""))
            cf = cancel_map.get((pi, m_num))
            if cf is None:
                continue
            for attr_el in m_el.findall("attributes"):
                for key_el in attr_el.findall("key"):
                    if key_el.find("cancel") is not None:
                        continue
                    if key_el.find("fifths") is None:
                        continue
                    cancel_el = ET.Element("cancel")
                    cancel_el.text = str(cf)
                    key_el.insert(0, cancel_el)
                    changed = True
    if not changed:
        return
    out_xml = prolog + ET.tostring(root, encoding="unicode")
    xml_path.write_text(out_xml, encoding="utf-8")


def write_musicxml_safe(score, out_path: str | Path) -> Path:
    """先安全补齐符杠并按调号/小节规则规范化变音记号显示，再写出标准 MusicXML（含 `<cancel>`）。"""
    _apply_safe_beaming(score)
    _normalize_score_accidentals(score)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        score.write("musicxml", out)
    except Exception:
        score.write("musicxml", out, makeNotation=False)
    try:
        _inject_musicxml_key_cancels(score, out)
    except Exception:
        pass
    return out


def reconstruct_to_musicxml(image_path: str | Path, dets: list[dict], out_path: str | Path) -> dict:
    from omr.io import imread_gray
    gray = imread_gray(image_path)
    if gray is None:
        raise ValueError(f"无法读取图像: {image_path}")
    score, diag = reconstruct_score(gray, dets)
    out = write_musicxml_safe(score, out_path)
    diag["musicxml"] = str(out)
    return diag
