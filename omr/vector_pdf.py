"""omr.vector_pdf — 矢量 PDF 双通道几何提取器（连续灰度渲染 + PyMuPDF 精确矢量谱线/小节线）。

- 对 MuseScore / Dorico / Sibelius / LilyPond / Verovio 直接导出的矢量 PDF：
  直接从 PDF 矢量路径 (`page.get_drawings()`) 提取 0.00 px 误差的 5 线谱与竖直小节线；
- 对扫描件 / 拍照 / 位图转曲 PDF：
  自动返回 `is_vector=False, staves=[], barlines=[]`，无缝回退到纯视觉灰度通道。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _cluster_staves_from_hlines(
    hlines: list[tuple[float, float, float]],  # (x1, x2, y) in px
) -> list[dict]:
    """将水平矢量线段按相似 x 跨度聚类，识别等间距 5 线谱。"""
    if len(hlines) < 5:
        return []
    # 按 x 跨度粗分组 (同系统 5 线谱的 x1, x2 几乎完全一致)
    hlines_sorted = sorted(hlines, key=lambda s: (round(s[0] / 25.0), round(s[1] / 25.0), s[2]))
    span_groups: list[list[tuple[float, float, float]]] = []
    for seg in hlines_sorted:
        placed = False
        for g in span_groups:
            gx1 = g[0][0]
            gx2 = g[0][1]
            if abs(seg[0] - gx1) <= 30.0 and abs(seg[1] - gx2) <= 30.0:
                g.append(seg)
                placed = True
                break
        if not placed:
            span_groups.append([seg])

    staves: list[dict] = []
    for g in span_groups:
        # 合并几乎重合的 y (如双描边或分段线)
        ys_raw = sorted(s[2] for s in g)
        ys: list[float] = []
        for y in ys_raw:
            if not ys or abs(y - ys[-1]) > 1.8:
                ys.append(y)
            else:
                ys[-1] = 0.5 * (ys[-1] + y)
        if len(ys) < 5:
            continue
        x1 = float(min(s[0] for s in g))
        x2 = float(max(s[1] for s in g))
        if x2 - x1 < 80.0:
            continue

        # 滑动寻找等间距 5 线组
        i = 0
        while i + 4 < len(ys):
            window = ys[i:i + 5]
            diffs = [window[k + 1] - window[k] for k in range(4)]
            mean_d = sum(diffs) / 4.0
            if 4.0 <= mean_d <= 45.0:
                std_d = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / 4.0)
                if std_d / mean_d <= 0.08:
                    staves.append({
                        "x1": x1,
                        "x2": x2,
                        "y_top": float(window[0]),
                        "y_bottom": float(window[4]),
                        "d_staff": float(mean_d),
                        "lines": [float(y) for y in window],
                        "source": "vector",
                    })
                    i += 5
                    continue
            i += 1

    staves.sort(key=lambda s: (s["y_top"], s["x1"]))
    return staves


def _extract_page_vectors(page, scale: float) -> dict:
    hlines: list[tuple[float, float, float]] = []
    vlines_raw: list[tuple[float, float, float]] = []  # (x, y1, y2) in px
    pw = page.rect.width * scale
    ph = page.rect.height * scale

    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []

    if not drawings:
        return {"is_vector": False, "staves": [], "barlines": []}

    # 若 PDF 内含未展平的 SVG viewBox 巨大坐标(远超 page.rect)，跳过矢量坐标避免误匹配
    max_raw_x = max((d["rect"].x1 for d in drawings if d.get("rect") is not None), default=0.0)
    max_raw_y = max((d["rect"].y1 for d in drawings if d.get("rect") is not None), default=0.0)
    if max_raw_x > page.rect.width * 1.8 or max_raw_y > page.rect.height * 1.8:
        return {"is_vector": False, "staves": [], "barlines": []}

    for d in drawings:
        items = d.get("items") or []
        rect = d.get("rect")
        # 处理细填充矩形 (很多排版软件把谱线/小节线存成 fill rect 而非 stroke line)
        if rect is not None and not any(it[0] == "l" for it in items):
            rw = (rect.x1 - rect.x0) * scale
            rh = (rect.y1 - rect.y0) * scale
            if rh <= 3.0 and rw >= min(120.0, 0.15 * pw):
                hlines.append((rect.x0 * scale, rect.x1 * scale, 0.5 * (rect.y0 + rect.y1) * scale))
            elif rw <= 3.5 and rh >= 18.0:
                vlines_raw.append((0.5 * (rect.x0 + rect.x1) * scale, rect.y0 * scale, rect.y1 * scale))
            continue

        for it in items:
            op = it[0]
            if op == "l":
                p1, p2 = it[1], it[2]
                dx = abs(p2.x - p1.x) * scale
                dy = abs(p2.y - p1.y) * scale
                if dy <= 1.5 and dx >= min(120.0, 0.15 * pw):
                    x1 = min(p1.x, p2.x) * scale
                    x2 = max(p1.x, p2.x) * scale
                    y = 0.5 * (p1.y + p2.y) * scale
                    hlines.append((x1, x2, y))
                elif dx <= 2.2 and dy >= 18.0:
                    x = 0.5 * (p1.x + p2.x) * scale
                    y1 = min(p1.y, p2.y) * scale
                    y2 = max(p1.y, p2.y) * scale
                    vlines_raw.append((x, y1, y2))
            elif op == "re":
                r = it[1]
                rw = (r.x1 - r.x0) * scale
                rh = (r.y1 - r.y0) * scale
                if rh <= 3.0 and rw >= min(120.0, 0.15 * pw):
                    hlines.append((r.x0 * scale, r.x1 * scale, 0.5 * (r.y0 + r.y1) * scale))
                elif rw <= 3.5 and rh >= 18.0:
                    vlines_raw.append((0.5 * (r.x0 + r.x1) * scale, r.y0 * scale, r.y1 * scale))

    staves = _cluster_staves_from_hlines(hlines)
    barlines: list[dict] = []
    if staves and vlines_raw:
        med_d = float(np.median([s["d_staff"] for s in staves]))
        min_h = 3.2 * med_d
        # 对 x 聚类去重并筛选跨越至少一条完整谱表的细竖线
        v_sorted = sorted(vlines_raw, key=lambda v: v[0])
        merged_v: list[list[float]] = []
        for vx, vy1, vy2 in v_sorted:
            if vy2 - vy1 < min_h:
                continue
            if not merged_v or abs(vx - merged_v[-1][0]) > 2.5:
                merged_v.append([vx, vy1, vy2])
            else:
                merged_v[-1][0] = 0.5 * (merged_v[-1][0] + vx)
                merged_v[-1][1] = min(merged_v[-1][1], vy1)
                merged_v[-1][2] = max(merged_v[-1][2], vy2)
        for vx, vy1, vy2 in merged_v:
            if vx < 0 or vx > pw or vy2 < 0 or vy1 > ph:
                continue
            # 必须至少覆盖一条完整谱表 [y_top+1, y_bottom-1]
            covers = any(vy1 <= s["y_top"] + 1.5 and vy2 >= s["y_bottom"] - 1.5 and s["x1"] - 4 <= vx <= s["x2"] + 4 for s in staves)
            if covers:
                barlines.append({
                    "cls": "barline",
                    "x1": vx - 1.5,
                    "y1": vy1,
                    "x2": vx + 1.5,
                    "y2": vy2,
                    "cx": vx,
                    "cy": 0.5 * (vy1 + vy2),
                    "conf": 0.99,
                    "source": "vector",
                })

    return {
        "is_vector": len(staves) > 0,
        "staves": staves,
        "barlines": barlines,
    }


def extract_pdf_pages_with_vectors(pdf_path: str | Path, dpi: int = 300, max_side: int = 3800) -> list[dict]:
    """用 PyMuPDF 将 PDF 每页渲染为连续灰度图（零二值化）并同步提取精确矢量谱线/小节线。"""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    pages_out: list[dict] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            longest_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
            scale = min(dpi / 72.0, float(max_side) / longest_pt)
            mat = pymupdf.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            vh = _extract_page_vectors(page, scale=scale)
            pages_out.append({
                "page_num": i + 1,
                "gray": gray,
                "is_vector": vh["is_vector"],
                "vector_hints": vh,
            })
    finally:
        doc.close()
    return pages_out
