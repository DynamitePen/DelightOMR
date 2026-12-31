"""omr.svg_truth — 从 Verovio 6.5.0 SVG 精确提取 159 类真实(非交换 w/h) YOLO 标注。

与旧版 `bootstrap_templates.py` / `build_domain_det_data.py` 的关键区别:
1. 完整累加所有祖先 `<g transform="translate(...) scale(...)">`(含 page-margin 500,500 偏移);
2. 直接解析 `<defs><path d="..."/>` 矢量贝塞尔边界框(亚像素精度,无需连通域猜框);
3. 覆盖全部活跃 Verovio 记谱类别(音符头 OnLine/InSpace、符干、符杠、符尾、升降号、
   调号、谱号、拍号、休止符、附点、三连音数字/括号、渐强渐弱 hairpin、连线、延音线、
   小节线、大括号、加线、演奏法、延音踏板、颤音/波音/回音、琶音、八度线、整系统谱表);
4. 所有类别使用真实(非交换) (w, h) 边框,彻底修复开源 YOLOv8x_Symbols.pt 上游 w/h 交换 bug。
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# SMuFL codepoint → 159 类映射表
# ---------------------------------------------------------------------------

DYNAMIC_GLYPHS: dict[str, str] = {
    "E520": "p",
    "E521": "m",
    "E522": "f",
    "E523": "r",
    "E524": "s",
    "E525": "z",
    "E527": "pppppp",
    "E528": "ppppp",
    "E529": "pppp",
    "E52A": "ppp",
    "E52B": "pp",
    "E52C": "mp",
    "E52D": "mf",
    "E52E": "pf",
    "E52F": "ff",
    "E530": "fff",
    "E531": "ffff",
    "E532": "fffff",
    "E533": "ffffff",
    "E534": "fp",
    "E535": "fz",
    "E536": "sf",
    "E537": "sfp",
    "E538": "sfpp",
    "E539": "sfz",
    "E53A": "sfzp",
    "E53B": "sffz",
    "E53C": "rf",
    "E53D": "rfz",
}

LETTER_TO_CLS = {
    "p": "dynamicP",
    "m": "dynamicM",
    "f": "dynamicF",
    "s": "dynamicS",
    "z": "dynamicZ",
    "r": "dynamicR",
}

# SMuFL 斜体力度字母相对步进宽度(粘连拆分的回退权重)
LETTER_ADVANCE = {
    "p": 1.00,
    "m": 1.45,
    "f": 0.85,
    "s": 0.80,
    "z": 0.85,
    "r": 0.78,
}

CLEF_GLYPHS = {
    "E050": "clefG",
    "E051": "clefG",
    "E052": "clefG",
    "E053": "clefG",
    "E054": "clefG",
    "E07A": "clefG",
    "E05C": "clefC",
    "E05D": "clefC",
    "E05E": "clefC",
    "E07B": "clefC",
    "E062": "clefF",
    "E063": "clefF",
    "E064": "clefF",
    "E065": "clefF",
    "E07C": "clefF",
    "E069": "clefUnpitchedPercussion",
    "E06A": "clefUnpitchedPercussion",
}

TIMESIG_GLYPHS = {
    "E080": "timeSig0",
    "E081": "timeSig1",
    "E082": "timeSig2",
    "E083": "timeSig3",
    "E084": "timeSig4",
    "E085": "timeSig5",
    "E086": "timeSig6",
    "E087": "timeSig7",
    "E088": "timeSig8",
    "E089": "timeSig9",
    "E08A": "timeSigCommon",
    "E08B": "timeSigCutCommon",
}

ACCID_GLYPHS = {
    "E260": "accidentalFlat",
    "E261": "accidentalNatural",
    "E262": "accidentalSharp",
    "E263": "accidentalDoubleSharp",
    "E264": "accidentalDoubleFlat",
    "E26A": "accidentalNatural",
    "E26B": "accidentalFlat",
    "E26C": "accidentalSharp",
}

KEY_ACCID_GLYPHS = {
    "E260": "keyFlat",
    "E261": "keyNatural",
    "E262": "keySharp",
}

REST_GLYPHS = {
    "E4E2": "restDoubleWhole",
    "E4E3": "restWhole",
    "E4E4": "restHalf",
    "E4E5": "restQuarter",
    "E4E6": "rest8th",
    "E4E7": "rest16th",
    "E4E8": "rest32nd",
    "E4E9": "rest64th",
    "E4EA": "rest128th",
}

FLAG_GLYPHS = {
    "E240": "flag8thUp",
    "E241": "flag8thDown",
    "E242": "flag16thUp",
    "E243": "flag16thDown",
    "E244": "flag32ndUp",
    "E245": "flag32ndDown",
    "E246": "flag64thUp",
    "E247": "flag64thDown",
    "E248": "flag128thUp",
    "E249": "flag128thDown",
}

ARTIC_GLYPHS = {
    "E4A0": "articAccentAbove",
    "E4A1": "articAccentBelow",
    "E4A2": "articStaccatoAbove",
    "E4A3": "articStaccatoBelow",
    "E4A4": "articTenutoAbove",
    "E4A5": "articTenutoBelow",
    "E4A6": "articStaccatissimoAbove",
    "E4A7": "articStaccatissimoBelow",
    "E4A8": "articStaccatissimoAbove",
    "E4A9": "articStaccatissimoBelow",
    "E4AC": "articMarcatoAbove",
    "E4AD": "articMarcatoBelow",
}

DIRECT_GLYPHS = {
    "E1E7": "augmentationDot",
    "E4C0": "fermataAbove",
    "E4C1": "fermataBelow",
    "E4CE": "caesura",
    "E566": "ornamentTrill",
    "E567": "ornamentTurn",
    "E568": "ornamentTurnInverted",
    "E56C": "ornamentMordent",
    "E56D": "ornamentMordent",
    "E650": "keyboardPedalPed",
    "E655": "keyboardPedalUp",
    "E610": "stringsDownBow",
    "E612": "stringsUpBow",
    "EAA9": "arpeggio",
    "EAAA": "arpeggio",
    "E044": "repeatDot",
    "E047": "segno",
    "E048": "coda",
    "E510": "ottavaBracket",
    "E881": "tuplet1",
    "E882": "tuplet2",
    "E883": "tuplet3",
    "E884": "tuplet4",
    "E885": "tuplet5",
    "E886": "tuplet6",
    "E887": "tuplet7",
    "E888": "tuplet8",
    "E889": "tuplet9",
}

NOTEHEAD_KIND = {
    "E0A0": "DoubleWhole",
    "E0A2": "Whole",
    "E0A3": "Half",
    "E0A4": "Black",
}

# ---------------------------------------------------------------------------
# SVG 变换与路径解析
# ---------------------------------------------------------------------------

_TRANSFORM_OP_RE = re.compile(r"(translate|scale)\s*\(([^)]+)\)")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_TOK_RE = re.compile(
    r"[MmLlHhVvQqCcSsTtZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)
_VIEWBOX_RE = re.compile(r'viewBox="([-\d.]+)\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)"')


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _apply_transform(
    cur: tuple[float, float, float, float], tf_str: str | None
) -> tuple[float, float, float, float]:
    """组合仿射变换 (tx, ty, sx, sy): x' = tx + sx*x, y' = ty + sy*y。"""
    if not tf_str:
        return cur
    tx, ty, sx, sy = cur
    for op, raw_args in _TRANSFORM_OP_RE.findall(tf_str):
        vals = [float(v) for v in _NUM_RE.findall(raw_args)]
        if not vals:
            continue
        if op == "translate":
            dx = vals[0]
            dy = vals[1] if len(vals) > 1 else 0.0
            tx += sx * dx
            ty += sy * dy
        elif op == "scale":
            nsx = vals[0]
            nsy = vals[1] if len(vals) > 1 else vals[0]
            sx *= nsx
            sy *= nsy
    return (tx, ty, sx, sy)


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    tf: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    tx, ty, sx, sy = tf
    ax1, ax2 = tx + sx * x1, tx + sx * x2
    ay1, ay2 = ty + sy * y1, ty + sy * y2
    return (min(ax1, ax2), min(ay1, ay2), max(ax1, ax2), max(ay1, ay2))


def _cubic_pt(p0, p1, p2, p3, t: float) -> tuple[float, float]:
    mt = 1.0 - t
    a = mt * mt * mt
    b = 3.0 * mt * mt * t
    c = 3.0 * mt * t * t
    d = t * t * t
    return (
        a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
        a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    )


def _quad_pt(p0, p1, p2, t: float) -> tuple[float, float]:
    mt = 1.0 - t
    a = mt * mt
    b = 2.0 * mt * t
    c = t * t
    return (
        a * p0[0] + b * p1[0] + c * p2[0],
        a * p0[1] + b * p1[1] + c * p2[1],
    )


def _parse_path_subpaths(d: str) -> list[list[tuple[float, float]]]:
    """解析 SVG path d 字符串，返回各子路径的采样点集合。"""
    toks = _PATH_TOK_RE.findall(d)
    subpaths: list[list[tuple[float, float]]] = []
    cur_pts: list[tuple[float, float]] = []
    cx = cy = 0.0
    sx = sy = 0.0
    last_cp: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    n = len(toks)
    cmd = ""

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while i < n:
        if _is_cmd(toks[i]):
            cmd = toks[i]
            i += 1
        if cmd in ("Z", "z"):
            cx, cy = sx, sy
            last_cp = None
            last_cmd = cmd
            if cur_pts:
                subpaths.append(cur_pts)
                cur_pts = []
            continue
        if cmd in ("M", "m"):
            first = True
            while i + 1 < n and not _is_cmd(toks[i]):
                x, y = float(toks[i]), float(toks[i + 1])
                i += 2
                if cmd == "m":
                    cx, cy = cx + x, cy + y
                else:
                    cx, cy = x, y
                if first:
                    if cur_pts:
                        subpaths.append(cur_pts)
                        cur_pts = []
                    sx, sy = cx, cy
                    first = False
                cur_pts.append((cx, cy))
                last_cp = None
                last_cmd = cmd
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            while i + 1 < n and not _is_cmd(toks[i]):
                x, y = float(toks[i]), float(toks[i + 1])
                i += 2
                if cmd == "l":
                    cx, cy = cx + x, cy + y
                else:
                    cx, cy = x, y
                cur_pts.append((cx, cy))
                last_cp = None
                last_cmd = cmd
        elif cmd in ("H", "h"):
            while i < n and not _is_cmd(toks[i]):
                x = float(toks[i])
                i += 1
                cx = cx + x if cmd == "h" else x
                cur_pts.append((cx, cy))
                last_cp = None
                last_cmd = cmd
        elif cmd in ("V", "v"):
            while i < n and not _is_cmd(toks[i]):
                y = float(toks[i])
                i += 1
                cy = cy + y if cmd == "v" else y
                cur_pts.append((cx, cy))
                last_cp = None
                last_cmd = cmd
        elif cmd in ("Q", "q"):
            while i + 3 < n and not _is_cmd(toks[i]):
                x1, y1, x2, y2 = (
                    float(toks[i]), float(toks[i + 1]),
                    float(toks[i + 2]), float(toks[i + 3]),
                )
                i += 4
                if cmd == "q":
                    p1 = (cx + x1, cy + y1)
                    p2 = (cx + x2, cy + y2)
                else:
                    p1, p2 = (x1, y1), (x2, y2)
                p0 = (cx, cy)
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    cur_pts.append(_quad_pt(p0, p1, p2, t))
                cx, cy = p2
                last_cp = p1
                last_cmd = cmd
        elif cmd in ("T", "t"):
            while i + 1 < n and not _is_cmd(toks[i]):
                x2, y2 = float(toks[i]), float(toks[i + 1])
                i += 2
                if last_cmd in ("Q", "q", "T", "t") and last_cp is not None:
                    p1 = (2 * cx - last_cp[0], 2 * cy - last_cp[1])
                else:
                    p1 = (cx, cy)
                p2 = (cx + x2, cy + y2) if cmd == "t" else (x2, y2)
                p0 = (cx, cy)
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    cur_pts.append(_quad_pt(p0, p1, p2, t))
                cx, cy = p2
                last_cp = p1
                last_cmd = cmd
        elif cmd in ("C", "c"):
            while i + 5 < n and not _is_cmd(toks[i]):
                x1, y1, x2, y2, x3, y3 = (
                    float(toks[i]), float(toks[i + 1]),
                    float(toks[i + 2]), float(toks[i + 3]),
                    float(toks[i + 4]), float(toks[i + 5]),
                )
                i += 6
                if cmd == "c":
                    p1 = (cx + x1, cy + y1)
                    p2 = (cx + x2, cy + y2)
                    p3 = (cx + x3, cy + y3)
                else:
                    p1, p2, p3 = (x1, y1), (x2, y2), (x3, y3)
                p0 = (cx, cy)
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    cur_pts.append(_cubic_pt(p0, p1, p2, p3, t))
                cx, cy = p3
                last_cp = p2
                last_cmd = cmd
        elif cmd in ("S", "s"):
            while i + 3 < n and not _is_cmd(toks[i]):
                x2, y2, x3, y3 = (
                    float(toks[i]), float(toks[i + 1]),
                    float(toks[i + 2]), float(toks[i + 3]),
                )
                i += 4
                if last_cmd in ("C", "c", "S", "s") and last_cp is not None:
                    p1 = (2 * cx - last_cp[0], 2 * cy - last_cp[1])
                else:
                    p1 = (cx, cy)
                if cmd == "s":
                    p2 = (cx + x2, cy + y2)
                    p3 = (cx + x3, cy + y3)
                else:
                    p2, p3 = (x2, y2), (x3, y3)
                p0 = (cx, cy)
                for t in (0.2, 0.4, 0.6, 0.8, 1.0):
                    cur_pts.append(_cubic_pt(p0, p1, p2, p3, t))
                cx, cy = p3
                last_cp = p2
                last_cmd = cmd
        else:
            i += 1
    if cur_pts:
        subpaths.append(cur_pts)
    return subpaths


def _pts_bbox(pts: list[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _union_bbox(
    boxes: list[tuple[float, float, float, float]]
) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _split_ligature_local_bboxes(
    sub_bboxes: list[tuple[float, float, float, float]],
    full_bbox: tuple[float, float, float, float],
    letters: str,
) -> list[tuple[float, float, float, float]]:
    """将多字母 SMuFL 连字字形拆分成 len(letters) 个局部 bbox(左→右)。"""
    n = len(letters)
    if n <= 1:
        return [full_bbox]

    # 合并包含关系(处理 p/o 内孔)与强横向重叠子路径
    boxes = sorted(sub_bboxes, key=lambda b: (b[0], -(b[2] - b[0]) * (b[3] - b[1])))
    merged: list[list[float]] = []
    for b in boxes:
        bx1, by1, bx2, by2 = b
        bw = max(bx2 - bx1, 1e-6)
        placed = False
        for m in merged:
            mx1, my1, mx2, my2 = m
            mw = max(mx2 - mx1, 1e-6)
            # 内孔包含
            if bx1 >= mx1 - 2 and by1 >= my1 - 2 and bx2 <= mx2 + 2 and by2 <= my2 + 2:
                placed = True
                break
            if mx1 >= bx1 - 2 and my1 >= by1 - 2 and mx2 <= bx2 + 2 and my2 <= by2 + 2:
                m[0], m[1], m[2], m[3] = bx1, by1, bx2, by2
                placed = True
                break
            # 横向强重叠(>85% 较窄宽度;避免斜体连字 sfz/rfz 被错误合并)
            ox = max(0.0, min(bx2, mx2) - max(bx1, mx1))
            if ox > 0.85 * min(bw, mw):
                m[0] = min(mx1, bx1)
                m[1] = min(my1, by1)
                m[2] = max(mx2, bx2)
                m[3] = max(my2, by2)
                placed = True
                break
        if not placed:
            merged.append([bx1, by1, bx2, by2])

    merged.sort(key=lambda b: b[0])
    if len(merged) == n:
        return [(b[0], b[1], b[2], b[3]) for b in merged]

    # 回退:按 SMuFL 相对步进宽度在 full_bbox 内按比例切分
    x1, y1, x2, y2 = full_bbox
    total_w = max(x2 - x1, 1e-6)
    weights = [LETTER_ADVANCE.get(ch, 1.0) for ch in letters]
    wsum = sum(weights)
    out = []
    cur_x = x1
    for w in weights:
        nw = total_w * (w / wsum)
        out.append((cur_x, y1, cur_x + nw, y2))
        cur_x += nw
    return out


def _elem_local_bbox(
    el: ET.Element,
    tf: tuple[float, float, float, float],
    defs_bboxes: dict[str, tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    """计算单个 SVG 图元(path/polygon/polyline/line/rect/ellipse/circle/use)在目标坐标系的 bbox。"""
    tag = _strip_ns(el.tag)
    tf2 = _apply_transform(tf, el.attrib.get("transform"))
    if tag == "path":
        d = el.attrib.get("d")
        if not d:
            return None
        sps = _parse_path_subpaths(d)
        pts = [p for sp in sps for p in sp]
        bb = _pts_bbox(pts)
        if bb is None:
            return None
        sw = float(el.attrib.get("stroke-width", "0") or 0) * 0.5
        if sw > 0:
            bb = (bb[0] - sw, bb[1] - sw, bb[2] + sw, bb[3] + sw)
        return _transform_bbox(bb, tf2)
    if tag in ("polygon", "polyline"):
        raw = el.attrib.get("points", "")
        nums = [float(v) for v in _NUM_RE.findall(raw)]
        pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        bb = _pts_bbox(pts)
        return _transform_bbox(bb, tf2) if bb else None
    if tag == "line":
        x1 = float(el.attrib.get("x1", 0))
        y1 = float(el.attrib.get("y1", 0))
        x2 = float(el.attrib.get("x2", 0))
        y2 = float(el.attrib.get("y2", 0))
        return _transform_bbox((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), tf2)
    if tag == "rect":
        x = float(el.attrib.get("x", 0))
        y = float(el.attrib.get("y", 0))
        w = float(el.attrib.get("width", 0))
        h = float(el.attrib.get("height", 0))
        return _transform_bbox((x, y, x + w, y + h), tf2)
    if tag == "ellipse":
        cx = float(el.attrib.get("cx", 0))
        cy = float(el.attrib.get("cy", 0))
        rx = float(el.attrib.get("rx", 0))
        ry = float(el.attrib.get("ry", 0))
        return _transform_bbox((cx - rx, cy - ry, cx + rx, cy + ry), tf2)
    if tag == "circle":
        cx = float(el.attrib.get("cx", 0))
        cy = float(el.attrib.get("cy", 0))
        r = float(el.attrib.get("r", 0))
        return _transform_bbox((cx - r, cy - r, cx + r, cy + r), tf2)
    if tag == "use":
        href = (
            el.attrib.get("{http://www.w3.org/1999/xlink}href")
            or el.attrib.get("href")
            or ""
        ).lstrip("#")
        bb = defs_bboxes.get(href)
        return _transform_bbox(bb, tf2) if bb else None
    return None


def _subtree_bbox(
    el: ET.Element,
    tf: tuple[float, float, float, float],
    defs_bboxes: dict[str, tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    boxes = []
    bb = _elem_local_bbox(el, tf, defs_bboxes)
    if bb is not None:
        boxes.append(bb)
    tf2 = _apply_transform(tf, el.attrib.get("transform"))
    for ch in el:
        if _strip_ns(ch.tag) == "g" and "placeholder" in ch.attrib.get("class", ""):
            continue
        cb = _subtree_bbox(ch, tf2, defs_bboxes)
        if cb is not None:
            boxes.append(cb)
    return _union_bbox(boxes)


def _mei_hairpin_forms(mei: str | None) -> dict[str, str]:
    """解析 MEI 中 <hairpin xml:id="..." form="cres|dim"/>。"""
    if not mei:
        return {}
    forms = {}
    for m in re.finditer(r"<hairpin\b([^>]*)/?>", mei):
        attrs = m.group(1)
        mid = re.search(r'xml:id="([^"]+)"', attrs)
        frm = re.search(r'form="([^"]+)"', attrs)
        if mid and frm:
            forms[mid.group(1)] = frm.group(1).lower()
    return forms


def _mei_dynam_values(mei: str | None) -> dict[str, str]:
    if not mei:
        return {}
    return dict(
        re.findall(r'<dynam[^>]*xml:id="([^"]+)"[^>]*>\s*([^<\s]+)', mei)
    )


def _hairpin_direction_from_svg(
    el: ET.Element,
    tf: tuple[float, float, float, float],
) -> str | None:
    """用 hairpin 两条斜线的左右垂直跨度判方向:左窄右宽 = crescendo。"""
    pts: list[tuple[float, float]] = []
    tf2 = _apply_transform(tf, el.attrib.get("transform"))
    for node in el.iter():
        tag = _strip_ns(node.tag)
        if tag == "polyline":
            nums = [float(v) for v in _NUM_RE.findall(node.attrib.get("points", ""))]
            for i in range(0, len(nums) - 1, 2):
                x, y = nums[i], nums[i + 1]
                pts.append((tf2[0] + tf2[2] * x, tf2[1] + tf2[3] * y))
        elif tag == "path":
            for sp in _parse_path_subpaths(node.attrib.get("d", "")):
                for x, y in sp:
                    pts.append((tf2[0] + tf2[2] * x, tf2[1] + tf2[3] * y))
        elif tag == "line":
            for xk, yk in (("x1", "y1"), ("x2", "y2")):
                x = float(node.attrib.get(xk, 0))
                y = float(node.attrib.get(yk, 0))
                pts.append((tf2[0] + tf2[2] * x, tf2[1] + tf2[3] * y))
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    xmin, xmax = min(xs), max(xs)
    w = xmax - xmin
    if w < 10:
        return None
    left_ys = [p[1] for p in pts if p[0] <= xmin + 0.25 * w]
    right_ys = [p[1] for p in pts if p[0] >= xmax - 0.25 * w]
    if not left_ys or not right_ys:
        return None
    lspan = max(left_ys) - min(left_ys)
    rspan = max(right_ys) - min(right_ys)
    if rspan > lspan + 1.0:
        return "dynamicCrescendoHairpin"
    if lspan > rspan + 1.0:
        return "dynamicDiminuendoHairpin"
    return None


def _extract_defs(root: ET.Element):
    """解析 <defs><path id="E..."/> 为全框 bbox 与子路径 bbox 列表。"""
    defs_bboxes: dict[str, tuple[float, float, float, float]] = {}
    defs_sub_bboxes: dict[str, list[tuple[float, float, float, float]]] = {}
    for el in root.iter():
        if _strip_ns(el.tag) != "defs":
            continue
        for ch in el:
            if _strip_ns(ch.tag) != "path":
                continue
            pid = ch.attrib.get("id")
            d = ch.attrib.get("d")
            if not pid or not d:
                continue
            tf = _apply_transform((0.0, 0.0, 1.0, 1.0), ch.attrib.get("transform"))
            sps = _parse_path_subpaths(d)
            sub_bbs = []
            for sp in sps:
                bb = _pts_bbox(sp)
                if bb is not None:
                    sub_bbs.append(_transform_bbox(bb, tf))
            full = _union_bbox(sub_bbs)
            if full is not None:
                defs_bboxes[pid] = full
                defs_sub_bboxes[pid] = sub_bbs
    return defs_bboxes, defs_sub_bboxes


def _smufl_code(href: str) -> str:
    h = href.lstrip("#")
    return h.split("-", 1)[0].upper()


def _use_href(el: ET.Element) -> str:
    return (
        el.attrib.get("{http://www.w3.org/1999/xlink}href")
        or el.attrib.get("href")
        or ""
    ).lstrip("#")


def _extract_system_staves(sys_el: ET.Element, tf: tuple[float, float, float, float], defs_bboxes):
    """合并同一 system 内所有 measure 的 5 线谱水平线 → (staff_bboxes, staff_lines_y_list)。"""
    hlines: list[tuple[float, float, float]] = []  # (y, x1, x2)
    tf_sys = _apply_transform(tf, sys_el.attrib.get("transform"))

    def _walk(node: ET.Element, cur_tf):
        t2 = _apply_transform(cur_tf, node.attrib.get("transform"))
        cls = node.attrib.get("class", "")
        if _strip_ns(node.tag) == "g" and cls == "staff":
            for ch in node:
                if _strip_ns(ch.tag) == "path":
                    d = ch.attrib.get("d", "")
                    m = re.match(
                        r"^\s*M\s*([-\d.]+)\s+([-\d.]+)\s*L\s*([-\d.]+)\s+([-\d.]+)\s*$",
                        d,
                    )
                    if m:
                        x1, y1, x2, y2 = (float(v) for v in m.groups())
                        if abs(y2 - y1) < 2.0 and abs(x2 - x1) > 100.0:
                            bb = _transform_bbox(
                                (min(x1, x2), y1, max(x1, x2), y2), t2
                            )
                            hlines.append(((bb[1] + bb[3]) * 0.5, bb[0], bb[2]))
            return
        for ch in node:
            _walk(ch, t2)

    for ch in sys_el:
        _walk(ch, tf_sys)

    if not hlines:
        return [], []

    # 聚类唯一 y 值(容差 5 viewBox 单位)
    hlines.sort(key=lambda r: r[0])
    y_levels: list[list[tuple[float, float, float]]] = []
    for row in hlines:
        if y_levels and abs(row[0] - y_levels[-1][0][0]) <= 5.0:
            y_levels[-1].append(row)
        else:
            y_levels.append([row])
    level_info = []
    for grp in y_levels:
        ym = sum(r[0] for r in grp) / len(grp)
        x1 = min(r[1] for r in grp)
        x2 = max(r[2] for r in grp)
        level_info.append((ym, x1, x2))

    # 估计相邻谱线间距 d_staff(取较小间距的中位数)
    gaps = [
        level_info[i + 1][0] - level_info[i][0]
        for i in range(len(level_info) - 1)
        if 40.0 <= level_info[i + 1][0] - level_info[i][0] <= 400.0
    ]
    d_staff = sorted(gaps)[len(gaps) // 2] if gaps else 180.0

    # 按间距 > 1.8 * d_staff 分成独立 5 线谱
    staves: list[list[tuple[float, float, float]]] = [[level_info[0]]]
    for item in level_info[1:]:
        if item[0] - staves[-1][-1][0] <= d_staff * 1.8:
            staves[-1].append(item)
        else:
            staves.append([item])

    staff_bboxes = []
    staff_ys = []
    for st in staves:
        ys = [r[0] for r in st]
        x1 = min(r[1] for r in st)
        x2 = max(r[2] for r in st)
        pad = d_staff * 0.05
        staff_bboxes.append((x1, min(ys) - pad, x2, max(ys) + pad))
        staff_ys.append((ys, d_staff))
    return staff_bboxes, staff_ys


def _is_on_line(cy: float, staff_ys: list[tuple[list[float], float]]) -> bool:
    """判断音符头中心 cy 是在线上(True)还是间内(False)，兼容加线。"""
    if not staff_ys:
        return True
    best_dist = 1e18
    best_ref = 0.0
    best_d = 180.0
    for ys, d in staff_ys:
        for y in ys:
            dist = abs(cy - y)
            if dist < best_dist:
                best_dist = dist
                best_ref = y
                best_d = d
    step = (cy - best_ref) / (0.5 * max(best_d, 1.0))
    nearest = round(step)
    return abs(nearest) % 2 == 0


def _pad_and_clip_px(
    bb_vb: tuple[float, float, float, float],
    sx: float,
    sy: float,
    img_w: int,
    img_h: int,
    min_w_px: float = 2.0,
    min_h_px: float = 2.0,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = bb_vb[0] * sx, bb_vb[1] * sy, bb_vb[2] * sx, bb_vb[3] * sy
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    w, h = x2 - x1, y2 - y1
    if w < min_w_px:
        cx = 0.5 * (x1 + x2)
        x1, x2 = cx - 0.5 * min_w_px, cx + 0.5 * min_w_px
    if h < min_h_px:
        cy = 0.5 * (y1 + y2)
        y1, y2 = cy - 0.5 * min_h_px, cy + 0.5 * min_h_px
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 - x1 < 1.5 or y2 - y1 < 1.5:
        return None
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# 主提取接口
# ---------------------------------------------------------------------------


def extract_annotations(
    svg: str,
    mei: str | None,
    classes159: list[str],
    img_w: int,
    img_h: int,
) -> tuple[list[tuple[int, float, float, float, float]], list[dict]]:
    """从 Verovio SVG 提取 159 类 YOLO 标注与结构化力度字形真值。

    返回:
        yolo_boxes: [(cid, cx_norm, cy_norm, w_norm, h_norm), ...]
        dyn_truth:  [{"value": str, "x1": px, "y1": px, "x2": px, "y2": px,
                      "cx": px, "cy": px}, ...]
    """
    cid_map = {c: i for i, c in enumerate(classes159)}
    root = ET.fromstring(svg)

    # 找到内层带 viewBox 的 <svg class="definition-scale">
    inner_svg = None
    for el in root.iter():
        if _strip_ns(el.tag) == "svg" and "viewBox" in el.attrib:
            inner_svg = el
            break
    if inner_svg is None:
        return [], []

    vb_vals = [float(v) for v in _NUM_RE.findall(inner_svg.attrib["viewBox"])]
    if len(vb_vals) != 4 or vb_vals[2] <= 0 or vb_vals[3] <= 0:
        return [], []
    vb_x, vb_y, vb_w, vb_h = vb_vals
    sx = img_w / vb_w
    sy = img_h / vb_h

    defs_bboxes, defs_sub_bboxes = _extract_defs(root)
    hp_forms = _mei_hairpin_forms(mei)
    mei_dyns = _mei_dynam_values(mei)

    yolo_boxes: list[tuple[int, float, float, float, float]] = []
    dyn_truth: list[dict] = []

    def _emit(cls_name: str, bb_vb: tuple[float, float, float, float],
              min_w_px: float = 2.0, min_h_px: float = 2.0):
        cid = cid_map.get(cls_name)
        if cid is None:
            return
        shifted = (bb_vb[0] - vb_x, bb_vb[1] - vb_y, bb_vb[2] - vb_x, bb_vb[3] - vb_y)
        px = _pad_and_clip_px(shifted, sx, sy, img_w, img_h, min_w_px, min_h_px)
        if px is None:
            return
        x1, y1, x2, y2 = px
        cx = 0.5 * (x1 + x2) / img_w
        cy = 0.5 * (y1 + y2) / img_h
        wn = (x2 - x1) / img_w
        hn = (y2 - y1) / img_h
        yolo_boxes.append((cid, cx, cy, wn, hn))

    def _emit_px(cls_name: str, px: tuple[float, float, float, float]):
        cid = cid_map.get(cls_name)
        if cid is None:
            return
        x1, y1, x2, y2 = px
        if x2 - x1 < 1.5 or y2 - y1 < 1.5:
            return
        cx = 0.5 * (x1 + x2) / img_w
        cy = 0.5 * (y1 + y2) / img_h
        wn = (x2 - x1) / img_w
        hn = (y2 - y1) / img_h
        yolo_boxes.append((cid, cx, cy, wn, hn))

    def _walk(
        el: ET.Element,
        tf: tuple[float, float, float, float],
        cur_staff_ys: list[tuple[list[float], float]],
        parent_cls: str = "",
        in_grace: bool = False,
    ):
        tag = _strip_ns(el.tag)
        cls_raw = el.attrib.get("class", "")
        cls_toks = set(cls_raw.split())
        if tag == "g" and "placeholder" in cls_toks:
            return

        tf2 = _apply_transform(tf, el.attrib.get("transform"))

        # system: 先合并生成整系统谱表 staff 框
        if tag == "g" and "system" in cls_toks:
            st_boxes, st_ys = _extract_system_staves(el, tf, defs_bboxes)
            for sb in st_boxes:
                _emit("staff", sb, min_w_px=4.0, min_h_px=4.0)
            for ch in el:
                _walk(ch, tf2, st_ys, cls_raw, in_grace)
            return

        # grpSym: 大括号
        if tag == "g" and "grpSym" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("brace", bb, min_w_px=6.0, min_h_px=10.0)
            return

        # barLine: 小节线
        if tag == "g" and "barLine" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("barline", bb, min_w_px=4.0, min_h_px=8.0)
            return

        # ledgerLines: 每条加线一个框
        if tag == "g" and "ledgerLines" in cls_toks:
            for ch in el:
                if _strip_ns(ch.tag) == "path":
                    bb = _elem_local_bbox(ch, tf2, defs_bboxes)
                    if bb is not None:
                        _emit("ledgerLine", bb, min_w_px=4.0, min_h_px=4.0)
            return

        # stem: 符干 (仅对直接图元计算紧框，并递归子 <g> 以提取内部的 <g class="flag">!)
        if tag == "g" and "stem" in cls_toks:
            stem_bbs = []
            for ch in el:
                if _strip_ns(ch.tag) != "g":
                    cbb = _elem_local_bbox(ch, tf2, defs_bboxes)
                    if cbb is not None:
                        stem_bbs.append(cbb)
            bb = _union_bbox(stem_bbs) if stem_bbs else _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("stem", bb, min_w_px=4.0, min_h_px=4.0)
            for ch in el:
                if _strip_ns(ch.tag) == "g":
                    _walk(ch, tf2, cur_staff_ys, cls_raw, in_grace)
            return

        # beam / beamSpan: 每块多边形符杠一个框
        if tag == "g" and ("beam" in cls_toks or "beamSpan" in cls_toks):
            has_poly = False
            for ch in el:
                if _strip_ns(ch.tag) == "polygon":
                    bb = _elem_local_bbox(ch, tf2, defs_bboxes)
                    if bb is not None:
                        _emit("beam", bb, min_w_px=4.0, min_h_px=4.0)
                        has_poly = True
            if has_poly:
                # beam 内部还包含 note/rest 等子元素，必须继续遍历！
                for ch in el:
                    if _strip_ns(ch.tag) != "polygon":
                        _walk(ch, tf2, cur_staff_ys, cls_raw, in_grace)
                return

        # slur / tie
        if tag == "g" and "slur" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("slur", bb, min_w_px=4.0, min_h_px=4.0)
            return
        if tag == "g" and "tie" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("tie", bb, min_w_px=4.0, min_h_px=4.0)
            return

        # tupletBracket
        if tag == "g" and "tupletBracket" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("tupletBracket", bb, min_w_px=4.0, min_h_px=4.0)
            return

        # hairpin: 渐强/渐弱
        if tag == "g" and "hairpin" in cls_toks:
            gid = el.attrib.get("id", "")
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                frm = hp_forms.get(gid)
                if not frm:
                    for tok in cls_toks:
                        if tok.startswith("id-"):
                            frm = hp_forms.get(tok[3:])
                            if frm:
                                break
                if frm and "cres" in frm:
                    cls_name = "dynamicCrescendoHairpin"
                elif frm and "dim" in frm:
                    cls_name = "dynamicDiminuendoHairpin"
                else:
                    cls_name = _hairpin_direction_from_svg(el, tf)
                if cls_name:
                    _emit(cls_name, bb, min_w_px=8.0, min_h_px=6.0)
            return

        # dots: Verovio 6.5.0 用 <ellipse> 画附点(不是 <use>)
        if tag == "g" and "dots" in cls_toks:
            for ch in el:
                ct = _strip_ns(ch.tag)
                if ct in ("ellipse", "circle", "use"):
                    bb = _elem_local_bbox(ch, tf2, defs_bboxes)
                    if bb is not None:
                        _emit("augmentationDot", bb, min_w_px=5.0, min_h_px=5.0)
            return

        # arpeg / octave
        if tag == "g" and "arpeg" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("arpeggio", bb, min_w_px=4.0, min_h_px=8.0)
            return
        if tag == "g" and "octave" in cls_toks:
            bb = _subtree_bbox(el, tf, defs_bboxes)
            if bb is not None:
                _emit("ottavaBracket", bb, min_w_px=6.0, min_h_px=6.0)
            return

        # dynam: 精确字母级拆框
        if tag == "g" and "dynam" in cls_toks:
            gid = el.attrib.get("id", "")
            uses = [ch for ch in el.iter() if _strip_ns(ch.tag) == "use"]
            glyph_letters = []
            glyph_px_boxes = []
            for u in uses:
                href = _use_href(u)
                code = _smufl_code(href)
                letters = DYNAMIC_GLYPHS.get(code)
                if not letters:
                    # 回退到 MEI 值(仅单 <use> 时可靠)
                    if len(uses) == 1 and gid in mei_dyns:
                        mv = mei_dyns[gid].strip().lower()
                        if mv and all(ch in LETTER_TO_CLS for ch in mv):
                            letters = mv
                if not letters:
                    continue
                full_local = defs_bboxes.get(href)
                if full_local is None:
                    continue
                sub_local = defs_sub_bboxes.get(href, [full_local])
                utf = _apply_transform(tf2, u.attrib.get("transform"))
                letter_locals = _split_ligature_local_bboxes(sub_local, full_local, letters)
                for ch_l, lbb in zip(letters, letter_locals):
                    wbb = _transform_bbox(lbb, utf)
                    shifted = (wbb[0] - vb_x, wbb[1] - vb_y, wbb[2] - vb_x, wbb[3] - vb_y)
                    px = _pad_and_clip_px(shifted, sx, sy, img_w, img_h, 3.0, 5.0)
                    if px is None:
                        continue
                    _emit_px(LETTER_TO_CLS[ch_l], px)
                    glyph_letters.append(ch_l)
                    glyph_px_boxes.append(px)
            if glyph_letters and glyph_px_boxes:
                gx1 = min(b[0] for b in glyph_px_boxes)
                gy1 = min(b[1] for b in glyph_px_boxes)
                gx2 = max(b[2] for b in glyph_px_boxes)
                gy2 = max(b[3] for b in glyph_px_boxes)
                dyn_truth.append({
                    "value": "".join(glyph_letters),
                    "x1": round(gx1, 1),
                    "y1": round(gy1, 1),
                    "x2": round(gx2, 1),
                    "y2": round(gy2, 1),
                    "cx": round(0.5 * (gx1 + gx2), 1),
                    "cy": round(0.5 * (gy1 + gy2), 1),
                })
            return

        # note 级判断是否装饰音(cue/grace)
        next_grace = in_grace or ("cue" in cls_toks) or ("grace" in cls_toks)

        # tempo: 跳过速度文字里的迷你节拍音符头(避免混入谱面音符真值)
        if tag == "g" and "tempo" in cls_toks:
            return

        # <use> 元素: 音符头/谱号/拍号/升降号/休止符/符尾/演奏法/附点/三连音数字等
        if tag == "use":
            href = _use_href(el)
            code = _smufl_code(href)
            bb = _elem_local_bbox(el, tf, defs_bboxes)
            if bb is None:
                return
            utf = _apply_transform(tf, el.attrib.get("transform"))
            is_small = next_grace or (abs(utf[2]) < 0.60)

            if "notehead" in parent_cls and code in NOTEHEAD_KIND:
                kind = NOTEHEAD_KIND[code]
                cy = 0.5 * (bb[1] + bb[3])
                pos = "OnLine" if _is_on_line(cy, cur_staff_ys) else "InSpace"
                if kind == "Whole" and is_small:
                    cls_name = f"noteheadWhole{pos}Small"
                elif kind == "DoubleWhole":
                    cls_name = f"noteheadDoubleWhole{pos}{'Small' if is_small else ''}"
                else:
                    cls_name = f"notehead{kind}{pos}{'Small' if is_small else ''}"
                _emit(cls_name, bb, min_w_px=4.0, min_h_px=4.0)
            elif "keyAccid" in parent_cls or "keySig" in parent_cls:
                cls_name = KEY_ACCID_GLYPHS.get(code)
                if cls_name:
                    _emit(cls_name, bb, min_w_px=4.0, min_h_px=6.0)
            elif "accid" in parent_cls:
                cls_name = ACCID_GLYPHS.get(code)
                if cls_name:
                    if is_small and f"{cls_name}Small" in cid_map:
                        cls_name = f"{cls_name}Small"
                    _emit(cls_name, bb, min_w_px=4.0, min_h_px=6.0)
            elif "dots" in parent_cls or code == "E1E7":
                _emit("augmentationDot", bb, min_w_px=3.0, min_h_px=3.0)
            elif code in CLEF_GLYPHS:
                _emit(CLEF_GLYPHS[code], bb, min_w_px=6.0, min_h_px=10.0)
            elif code in TIMESIG_GLYPHS:
                _emit(TIMESIG_GLYPHS[code], bb, min_w_px=5.0, min_h_px=8.0)
            elif code in REST_GLYPHS:
                _emit(REST_GLYPHS[code], bb, min_w_px=4.0, min_h_px=4.0)
            elif code in FLAG_GLYPHS:
                cls_name = FLAG_GLYPHS[code]
                if is_small and f"{cls_name}Small" in cid_map:
                    cls_name = f"{cls_name}Small"
                _emit(cls_name, bb, min_w_px=4.0, min_h_px=6.0)
            elif code in ARTIC_GLYPHS:
                _emit(ARTIC_GLYPHS[code], bb, min_w_px=3.0, min_h_px=3.0)
            elif code in DIRECT_GLYPHS:
                _emit(DIRECT_GLYPHS[code], bb, min_w_px=3.0, min_h_px=3.0)
            return

        # 递归子节点
        for ch in el:
            _walk(ch, tf2, cur_staff_ys, cls_raw or parent_cls, next_grace)

    _walk(inner_svg, (0.0, 0.0, 1.0, 1.0), [])
    return yolo_boxes, dyn_truth


def load_classes159(path: str | Path | None = None) -> list[str]:
    from omr.paths import DATA_ROOT
    return Path(path or str(DATA_ROOT / "classes159.txt")).read_text(encoding="utf-8").strip().splitlines()


def extract_yolo159(
    svg: str,
    mei: str | None,
    classes159: list[str],
    img_w: int,
    img_h: int,
) -> list[str]:
    boxes, _ = extract_annotations(svg, mei, classes159, img_w, img_h)
    return [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
