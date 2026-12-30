"""omr.dynamics_grouping — 字母级力度框（P/M/F/S/Z/R）→ 标准组合力度值（pp/mf/ff/sfz…）。

零旧版模板匹配/二值化依赖，供 `omr.reconstruct` 与锁定评测脚本复用。
"""
from __future__ import annotations


def _box_iou_and_min_overlap(a, b):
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


def _group_letter_dynamics(
    boxes,
    names=None,
    y_tol=None,
    gap_ratio=1.1,
    iou_nms=0.45,
    score_mode="min",
    skip_nms: bool = False,
):
    """字母级力度(P/M/F/S/Z/R)→ 组合值(pp/mf/ff/sfz…)。

    三步:
    1) 类无关 NMS(防止同位置不同字母重复框被错误拼成 fp/ff/pp);
    2) 按 cy 聚类成"行"(默认 y_tol 自适应为 max(20, 0.8 * 中位框高));
    3) 行内按 cx 贪心分组,限制 gap ∈ [-0.35*w, gap_ratio*w]。
    """
    del names
    LETTERS = {
        "dynamicP": "p", "dynamicM": "m", "dynamicF": "f",
        "dynamicS": "s", "dynamicZ": "z", "dynamicR": "r",
    }
    letters = [b for b in boxes if b[0] in LETTERS]
    if not letters:
        return []

    # Step 1: 类无关 IoU NMS（若上游已完成向量化 NMS 可传 skip_nms=True 省去重复开销）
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

    # Step 2: 自适应 y_tol 行聚类
    heights = sorted(max(1.0, b[5] - b[3]) for b in letters)
    med_h = heights[len(heights) // 2]
    eff_y_tol = max(20.0, 0.8 * med_h) if y_tol is None else y_tol

    letters.sort(key=lambda b: b[7])  # by cy
    rows = []
    cur_row = [letters[0]]
    for b in letters[1:]:
        if b[7] - cur_row[-1][7] <= eff_y_tol:
            cur_row.append(b)
        else:
            rows.append(cur_row)
            cur_row = [b]
    rows.append(cur_row)

    # Step 3: 行内按 cx 贪心分组
    groups = []
    for row in rows:
        row.sort(key=lambda b: b[6])  # by cx
        cur = None
        for name, conf, x1, y1, x2, y2, cx, cy in row:
            if cur is not None:
                gap = x1 - cur["x2"]
                letter_w = max((x2 - x1), (cur["x2"] - cur["x1"]), 12)
                if -0.35 * letter_w <= gap <= gap_ratio * letter_w:
                    cur["x1"] = min(cur["x1"], x1)
                    cur["x2"] = max(cur["x2"], x2)
                    cur["y1"] = min(cur["y1"], y1)
                    cur["y2"] = max(cur["y2"], y2)
                    cur["text"] += LETTERS[name]
                    cur["confs"].append(conf)
                    continue
            cur = {
                "x1": x1, "x2": x2, "y1": y1, "y2": y2,
                "text": LETTERS[name], "confs": [conf],
            }
            groups.append(cur)

    MAP = {
        "pppp": "pppp", "ppp": "ppp", "pp": "pp", "p": "p",
        "mp": "mp", "mf": "mf",
        "f": "f", "ff": "ff", "fff": "fff", "ffff": "ffff",
        "fp": "fp", "pf": "pf",
        "sf": "sf", "sfz": "sfz", "sff": "sff", "sffz": "sffz", "sfp": "sfp",
        "fz": "fz", "rf": "rf", "rfz": "rfz",
    }
    out = []
    for g in groups:
        v = MAP.get(g["text"])
        if not v:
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
            "value": v,
            "x": g["x1"], "w": g["x2"] - g["x1"],
            "y1": g["y1"], "y2": g["y2"],
            "y": (g["y1"] + g["y2"]) / 2,
            "h": g["y2"] - g["y1"],
            "score": score,
        })
    return out


group_letter_dynamics = _group_letter_dynamics
