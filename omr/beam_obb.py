"""omr.beam_obb — 严格竖直端边平行四边形符杠 (beam_full / beam_hook) 几何与推理模块。

真实印刷乐谱的符杠在几何上是「左右边严格垂直、上下边倾斜平行」的平行四边形:
  (x1, y1_mid, x2, y2_mid, thickness, slope)
相比水平矩形 (AABB):
- 多层斜向 8/16/32 分符杠完全不重叠;
- 精确区分主连续符杠 (beam_full) 与附点/细碎短半杠 (beam_hook);
- 通过 beam_y_at_x() 直接计算符杠在每根符干 x 处的精确交点 y，杜绝跨声部串扰。
"""
from __future__ import annotations

import math

import numpy as np


def obb_corners_to_parallelogram(corners_4x2, cls_name: str, conf: float) -> dict:
    """Convert any 4-corner rotated OBB polygon into a canonical vertical-sided parallelogram."""
    pts = np.asarray(corners_4x2, dtype=np.float64).reshape(4, 2)
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())

    e01 = pts[1] - pts[0]
    e12 = pts[2] - pts[1]
    l01 = float(np.hypot(e01[0], e01[1]))
    l12 = float(np.hypot(e12[0], e12[1]))
    if l01 >= l12:
        L, h_perp, vec = l01, l12, e01
    else:
        L, h_perp, vec = l12, l01, e12
    if vec[0] < 0:
        vec = -vec
    theta = math.atan2(float(vec[1]), float(vec[0]))
    # Clamp steepness so vertical beam projection never explodes (|cos(theta)| >= 0.5, i.e. <= 60 deg)
    cos_t = math.cos(theta)
    if abs(cos_t) < 0.5:
        theta = math.copysign(math.pi / 3.0, theta)
        cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    x1 = cx - 0.5 * L * cos_t
    x2 = cx + 0.5 * L * cos_t
    y1 = cy - 0.5 * L * sin_t
    y2 = cy + 0.5 * L * sin_t
    thickness = h_perp / max(0.5, abs(cos_t))
    slope = (y2 - y1) / max(1.0, x2 - x1)
    ht = 0.5 * thickness
    poly = [
        (float(x1), float(y1 - ht)),
        (float(x2), float(y2 - ht)),
        (float(x2), float(y2 + ht)),
        (float(x1), float(y1 + ht)),
    ]
    return {
        "cls": cls_name,
        "conf": float(conf),
        "x1": float(x1),
        "x2": float(x2),
        "y1": float(y1),
        "y2": float(y2),
        "cx": cx,
        "cy": cy,
        "w": float(max(1.0, x2 - x1)),
        "thickness": float(thickness),
        "slope": float(slope),
        "poly": poly,
    }


def beam_y_at_x(beam_poly: dict, x: float) -> float:
    return float(beam_poly["y1"]) + float(beam_poly["slope"]) * (float(x) - float(beam_poly["x1"]))


def _merge_collinear_beams(beams: list[dict], d_est: float) -> list[dict]:
    """合并首尾相接或微重叠的共线 beam_full 片段（如 Verovio 分段渲染的内层 16/32 分符杠）。"""
    if len(beams) <= 1:
        return beams
    d = max(4.0, float(d_est))
    hooks = [dict(b) for b in beams if b.get("cls") != "beam_full"]
    fulls = [dict(b) for b in beams if b.get("cls") == "beam_full"]
    if len(fulls) <= 1:
        return fulls + hooks

    def _can_merge(a: dict, b: dict) -> bool:
        if float(a["x1"]) > float(b["x1"]):
            a, b = b, a
        gap = float(b["x1"]) - float(a["x2"])
        if not (-0.50 * d <= gap <= 0.35 * d):
            return False
        if abs(float(a.get("slope", 0.0)) - float(b.get("slope", 0.0))) > 0.09:
            return False
        ta = float(a.get("thickness", 0.5 * d))
        tb = float(b.get("thickness", 0.5 * d))
        if abs(ta - tb) > 0.45 * d:
            return False
        xj = 0.5 * (float(a["x2"]) + float(b["x1"]))
        if abs(beam_y_at_x(a, xj) - beam_y_at_x(b, xj)) > 0.32 * d:
            return False
        return True

    def _do_merge(a: dict, b: dict) -> dict:
        ax1, ax2 = float(a["x1"]), float(a["x2"])
        bx1, bx2 = float(b["x1"]), float(b["x2"])
        nx1 = min(ax1, bx1)
        nx2 = max(ax2, bx2)
        ny1 = float(a["y1"]) if ax1 <= bx1 else float(b["y1"])
        ny2 = float(b["y2"]) if bx2 >= ax2 else float(a["y2"])
        wa = max(1.0, ax2 - ax1)
        wb = max(1.0, bx2 - bx1)
        ta = float(a.get("thickness", 0.5 * d))
        tb = float(b.get("thickness", 0.5 * d))
        nthick = (ta * wa + tb * wb) / (wa + wb)
        nslope = (ny2 - ny1) / max(1.0, nx2 - nx1)
        ht = 0.5 * nthick
        return {
            "cls": "beam_full",
            "conf": max(float(a.get("conf", 1.0)), float(b.get("conf", 1.0))),
            "x1": nx1,
            "x2": nx2,
            "y1": ny1,
            "y2": ny2,
            "cx": 0.5 * (nx1 + nx2),
            "cy": 0.5 * (ny1 + ny2),
            "w": max(1.0, nx2 - nx1),
            "thickness": nthick,
            "slope": nslope,
            "poly": [
                (nx1, ny1 - ht),
                (nx2, ny2 - ht),
                (nx2, ny2 + ht),
                (nx1, ny1 + ht),
            ],
        }

    changed = True
    while changed and len(fulls) > 1:
        changed = False
        fulls.sort(key=lambda b: (float(b["x1"]), float(b["y1"])))
        merged_list: list[dict] = []
        used = [False] * len(fulls)
        for i in range(len(fulls)):
            if used[i]:
                continue
            cur = fulls[i]
            used[i] = True
            for j in range(i + 1, len(fulls)):
                if used[j]:
                    continue
                if _can_merge(cur, fulls[j]):
                    cur = _do_merge(cur, fulls[j])
                    used[j] = True
                    changed = True
            merged_list.append(cur)
        fulls = merged_list
    return fulls + hooks


def count_beams_and_groups_from_parallelograms(
    chord_evs: list[dict],
    beam_polys: list[dict],
    d: float,
) -> tuple[list[int], list[list[int]]]:
    """Compute exact per-event beam counts (0..4) and Union-Find beam groups from parallelograms."""
    n = len(chord_evs)
    counts = [0] * n
    if not chord_evs or not beam_polys:
        return counts, []
    beam_polys = _merge_collinear_beams(beam_polys, d)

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

    # Map each beam_full polygon to the stems intersecting it in their outer tip zone
    beam_touches: list[list[int]] = [[] for _ in beam_polys]

    for i, ev in enumerate(chord_evs):
        s = ev.get("stem")
        if s is None:
            continue
        sx = float(s["cx"])
        sy1, sy2 = float(s["y1"]), float(s["y2"])
        mid_s = 0.5 * (sy1 + sy2)
        sdir = ev.get("stem_dir", "none")
        if sdir == "up":
            tip_lo, tip_hi = sy1 - 0.70 * d, mid_s + 0.35 * d
        elif sdir == "down":
            tip_lo, tip_hi = mid_s - 0.35 * d, sy2 + 0.70 * d
        else:
            tip_lo, tip_hi = sy1 - 0.70 * d, sy2 + 0.70 * d

        hits: list[tuple[float, dict, int]] = []
        for bi, b in enumerate(beam_polys):
            if not (float(b["x1"]) - 0.40 * d <= sx <= float(b["x2"]) + 0.40 * d):
                continue
            y_hit = beam_y_at_x(b, sx)
            if tip_lo <= y_hit <= tip_hi:
                hits.append((y_hit, b, bi))
                beam_touches[bi].append(i)

        if not hits:
            continue
        # Deduplicate hits on the SAME stem purely by vertical proximity (0.35*d):
        # touching collinear segments at the same beam level must never double-count!
        hits.sort(key=lambda t: (0 if t[1].get("cls") == "beam_full" else 1, -max(1.0, float(t[1]["x2"]) - float(t[1]["x1"])), -float(t[1].get("conf", 1.0))))
        uniq: list[tuple[float, dict]] = []
        for y_hit, b, _bi in hits:
            if any(abs(y_hit - uy) <= 0.35 * d for uy, _ub in uniq):
                continue
            uniq.append((y_hit, b))
        counts[i] = min(4, len(uniq))

    # Build exact beam groups strictly from beam_full parallelograms
    for bi, idxs in enumerate(beam_touches):
        if beam_polys[bi].get("cls") != "beam_full" or len(idxs) < 2:
            continue
        for k in range(1, len(idxs)):
            _union(idxs[0], idxs[k])

    grp_map: dict[int, list[int]] = {}
    for i in range(n):
        if counts[i] > 0:
            grp_map.setdefault(_find(i), []).append(i)
    groups = [sorted(v) for v in grp_map.values() if len(v) >= 2]
    return counts, groups


def _dedup_page_beams(beams: list[dict], d_est: float) -> list[dict]:
    if len(beams) <= 1:
        return beams
    ordered = sorted(beams, key=lambda b: -float(b.get("conf", 1.0)))
    kept: list[dict] = []
    for b in ordered:
        bw = max(1.0, float(b["x2"]) - float(b["x1"]))
        dup = False
        for k in kept:
            kw = max(1.0, float(k["x2"]) - float(k["x1"]))
            h_ov = max(0.0, min(float(b["x2"]), float(k["x2"])) - max(float(b["x1"]), float(k["x1"])))
            if h_ov < 0.55 * min(bw, kw):
                continue
            mid_x = 0.5 * (max(float(b["x1"]), float(k["x1"])) + min(float(b["x2"]), float(k["x2"])))
            if abs(beam_y_at_x(b, mid_x) - beam_y_at_x(k, mid_x)) <= 0.35 * d_est:
                dup = True
                break
        if not dup:
            kept.append(b)
    return _merge_collinear_beams(kept, d_est)


def detect_beams_obb(
    gray: np.ndarray,
    staff_boxes: list[dict],
    obb_model,
    imgsz: int = 1024,
    conf: float = 0.30,
) -> list[dict]:
    """Run tiled YOLOv8-OBB inference and return deduplicated page-space beam parallelograms."""
    import cv2
    from omr.two_stage import _make_tiles

    if gray is None or gray.size == 0 or not staff_boxes:
        return []
    H, W = gray.shape[:2]
    d_est = float(np.median([max(4.0, (b["y2"] - b["y1"]) / 4.0) for b in staff_boxes]))
    tiles = _make_tiles(H, W, staff_boxes)
    all_beams: list[dict] = []
    for tx1, ty1, tx2, ty2, _le, _re in tiles:
        tile = gray[ty1:ty2, tx1:tx2]
        if tile.size == 0:
            continue
        bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        res = obb_model.predict(source=bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
        obb = getattr(res, "obb", None)
        if obb is None or len(obb) == 0:
            continue
        xyxyxyxy = obb.xyxyxyxy.cpu().numpy()
        confs = obb.conf.cpu().numpy()
        clss = obb.cls.cpu().numpy()
        names = res.names
        for pts_4x2, cf, cid in zip(xyxyxyxy, confs, clss):
            shifted = pts_4x2.copy()
            shifted[:, 0] += float(tx1)
            shifted[:, 1] += float(ty1)
            all_beams.append(obb_corners_to_parallelogram(shifted, names[int(cid)], float(cf)))
    return _dedup_page_beams(all_beams, d_est)


_DUR_TYPE_TO_MAX_BEAMS = {
    "maxima": 0,
    "long": 0,
    "breve": 0,
    "whole": 0,
    "half": 0,
    "quarter": 0,
    "eighth": 1,
    "16th": 2,
    "32nd": 3,
    "64th": 4,
    "128th": 5,
    "256th": 6,
}


def _max_beam_levels_for_ql(ql: float) -> int:
    """Maximum legal MusicXML beam levels for a given quarterLength duration (fallback)."""
    if ql >= 0.99:
        return 0
    if ql >= 0.40:
        return 1
    if ql >= 0.20:
        return 2
    if ql >= 0.10:
        return 3
    return 4


def _max_beam_levels_for_duration(dur_obj) -> int:
    """Maximum legal MusicXML beam levels using `dur_obj.type` first (safe for tuplets!)."""
    if dur_obj is None:
        return 0
    dtype = str(getattr(dur_obj, "type", "") or "").lower()
    if dtype in _DUR_TYPE_TO_MAX_BEAMS:
        return _DUR_TYPE_TO_MAX_BEAMS[dtype]
    return _max_beam_levels_for_ql(float(getattr(dur_obj, "quarterLength", 1.0)))


def _dedup_stem_beam_hits(hits: list[tuple[float, dict, int]], d: float) -> list[tuple[float, dict, int]]:
    # On the same stem x, any hits within 0.35*d vertically are the same beam level;
    # prefer beam_full over beam_hook, wider span, then higher confidence.
    hits.sort(
        key=lambda t: (
            0 if t[1].get("cls") == "beam_full" else 1,
            -max(1.0, float(t[1]["x2"]) - float(t[1]["x1"])),
            -float(t[1].get("conf", 1.0)),
        )
    )
    uniq: list[tuple[float, dict, int]] = []
    for y_hit, b, bi in hits:
        if any(abs(y_hit - uy) <= 0.35 * d for uy, _ub, _ubi in uniq):
            continue
        uniq.append((y_hit, b, bi))
    return uniq


def _clear_note_beams_from(obj, lv_idx: int) -> None:
    """Truncate/clear a note's beams strictly starting at `lv_idx` (0-based)."""
    from music21 import beam as m21beam

    if lv_idx <= 0:
        obj.beams = m21beam.Beams()
        return
    bl = obj.beams.beamsList
    if lv_idx >= len(bl):
        return
    kept = m21beam.Beams()
    for prev in bl[:lv_idx]:
        if prev.type == "partial":
            kept.append("partial", prev.direction or "right")
        else:
            kept.append(prev.type)
    obj.beams = kept


def apply_parallelogram_beams_to_events(
    ev_objs: list[tuple[dict, object]],
    beam_polys: list[dict],
    d: float,
) -> bool:
    """Write span-first, MusicXML-legal `<beam>` tags onto a voice's notes from parallelograms.

    Key guarantees:
    - Uses `duration.type` first so triplets/tuplets never get illegal extra beam levels.
    - Span-first bridging: every `beam_full` matching >= 2 notes bridges interior beamable
      notes `[i_start .. i_end]` with non-conflicting stem direction into one unbroken run.
    - Strict MusicXML legality: level-0 (`<beam number="1">`) NEVER emits `partial` hooks;
      any singleton or unclosed level-0 note clears cleanly to a flag.
    """
    from music21 import beam as m21beam

    if not ev_objs or not beam_polys:
        return False
    beam_polys = _merge_collinear_beams(beam_polys, d)

    # Keep only beamable chord/note events (skip rests, grace notes, quarter+ durations)
    beamable: list[tuple[float, dict, object, int, str]] = []
    for ev, obj in ev_objs:
        if ev.get("kind") != "chord" or obj is None or getattr(obj, "isRest", False):
            continue
        dur_obj = getattr(obj, "duration", None)
        if dur_obj is None or dur_obj.isGrace:
            continue
        max_lv = _max_beam_levels_for_duration(dur_obj)
        if max_lv < 1:
            continue
        s = ev.get("stem")
        sx = float(s["cx"]) if s is not None else float(ev["x"])
        sdir = str(ev.get("stem_dir", "none"))
        beamable.append((sx, ev, obj, max_lv, sdir))

    if not beamable:
        return False
    beamable.sort(key=lambda t: t[0])

    # Collect per-event deduplicated beam hits ordered outermost (level 0) -> innermost
    poly_members: dict[int, list[tuple[int, int]]] = {}
    for idx_e, (sx, ev, _obj, max_lv, sdir) in enumerate(beamable):
        s = ev.get("stem")
        if s is not None:
            sy1, sy2 = float(s["y1"]), float(s["y2"])
            mid_s = 0.5 * (sy1 + sy2)
            if sdir == "up":
                tip_lo, tip_hi = sy1 - 0.70 * d, mid_s + 0.35 * d
            elif sdir == "down":
                tip_lo, tip_hi = mid_s - 0.35 * d, sy2 + 0.70 * d
            else:
                tip_lo, tip_hi = sy1 - 0.70 * d, sy2 + 0.70 * d
        else:
            ys = [float(h["cy"]) for h in ev.get("noteheads", [])]
            y_ref = float(np.mean(ys)) if ys else 0.0
            tip_lo, tip_hi = y_ref - 6.0 * d, y_ref + 6.0 * d

        hits: list[tuple[float, dict, int]] = []
        for bi, b in enumerate(beam_polys):
            if not (float(b["x1"]) - 0.40 * d <= sx <= float(b["x2"]) + 0.40 * d):
                continue
            y_hit = beam_y_at_x(b, sx)
            if tip_lo <= y_hit <= tip_hi:
                hits.append((y_hit, b, bi))
        uniq = _dedup_stem_beam_hits(hits, d)
        if sdir == "down":
            uniq.sort(key=lambda t: -t[0])
        else:
            uniq.sort(key=lambda t: t[0])
        uniq = uniq[:max_lv]
        for lv_i, (_yh, _b, bi) in enumerate(uniq):
            poly_members.setdefault(bi, []).append((idx_e, lv_i))

    # Span-first assignment: bridge interior beamable notes inside [i_start .. i_end]
    raw_tags: list[dict[int, tuple[str, str | None]]] = [{} for _ in beamable]
    span_dir_hints: dict[int, str] = {}

    def _set_tag(ei: int, lv: int, val: tuple[str, str | None]) -> None:
        prev = raw_tags[ei].get(lv)
        if prev is None or (prev[0] == "partial" and val[0] != "partial"):
            raw_tags[ei][lv] = val

    # Sort polygons outermost-span-first so level 0 establishes clean runs before inner hooks
    for bi, members in poly_members.items():
        b = beam_polys[bi]
        members_sorted = sorted(members, key=lambda t: t[0])
        if b.get("cls") == "beam_full" and len(members_sorted) >= 2:
            by_lv: dict[int, list[int]] = {}
            for ei, lv in members_sorted:
                by_lv.setdefault(lv, []).append(ei)
            for lv, idxs in sorted(by_lv.items()):
                idxs = sorted(set(idxs))
                if len(idxs) == 1:
                    if lv >= 1:
                        ei = idxs[0]
                        sx = beamable[ei][0]
                        hdir = "left" if 0.5 * (float(b["x1"]) + float(b["x2"])) < sx else "right"
                        _set_tag(ei, lv, ("partial", hdir))
                    continue
                n_up = sum(1 for gi in idxs if beamable[gi][4] == "up")
                n_dn = sum(1 for gi in idxs if beamable[gi][4] == "down")
                dom_dir = "up" if n_up > n_dn else ("down" if n_dn > n_up else "none")
                i_start, i_end = idxs[0], idxs[-1]
                # Bridge interior notes in [i_start .. i_end] unless max_lv <= lv or stem dir strictly opposes
                sub_runs: list[list[int]] = []
                cur_run: list[int] = []
                for k in range(i_start, i_end + 1):
                    k_max_lv = beamable[k][3]
                    k_sdir = beamable[k][4]
                    dir_conflict = (
                        dom_dir in ("up", "down")
                        and k_sdir in ("up", "down")
                        and k_sdir != dom_dir
                    )
                    if lv < k_max_lv and not dir_conflict:
                        cur_run.append(k)
                    else:
                        if cur_run:
                            sub_runs.append(cur_run)
                            cur_run = []
                if cur_run:
                    sub_runs.append(cur_run)
                for run in sub_runs:
                    if len(run) == 1:
                        if lv >= 1:
                            ei = run[0]
                            sx = beamable[ei][0]
                            hdir = "left" if 0.5 * (float(b["x1"]) + float(b["x2"])) < sx else "right"
                            _set_tag(ei, lv, ("partial", hdir))
                        continue
                    for pos, ei in enumerate(run):
                        if pos == 0:
                            _set_tag(ei, lv, ("start", None))
                        elif pos == len(run) - 1:
                            _set_tag(ei, lv, ("stop", None))
                        else:
                            _set_tag(ei, lv, ("continue", None))
                        if lv == 0 and dom_dir in ("up", "down"):
                            span_dir_hints.setdefault(ei, dom_dir)
        else:
            for ei, lv in members_sorted:
                if lv >= 1:
                    sx = beamable[ei][0]
                    hdir = "left" if 0.5 * (float(b["x1"]) + float(b["x2"])) < sx else "right"
                    _set_tag(ei, lv, ("partial", hdir))

    applied = False
    for idx_e, (_sx, _ev, obj, max_lv, _sdir) in enumerate(beamable):
        tags = raw_tags[idx_e]
        if not tags:
            continue
        lv_keys = [lv for lv in sorted(tags.keys()) if lv < max_lv]
        if not lv_keys or lv_keys[0] != 0:
            continue
        seq_tags: list[tuple[str, str | None]] = []
        for expected_lv, lv in enumerate(lv_keys):
            if lv != expected_lv:
                break
            seq_tags.append(tags[lv])
        if not seq_tags or seq_tags[0][0] == "partial":
            continue
        new_beams = m21beam.Beams()
        for btype, bdir in seq_tags:
            if btype == "partial":
                new_beams.append("partial", bdir or "right")
            else:
                new_beams.append(btype)
        obj.beams = new_beams
        applied = True

    if not applied:
        return False

    # Strict legality pass:
    # 1) Level 0 (<beam number="1">) MUST NEVER emit `partial`; orphan/unclosed notes clear completely.
    open0: int | None = None
    for idx_e, (_sx, _ev, obj, _ml, _sd) in enumerate(beamable):
        bl = obj.beams.beamsList
        if not bl:
            if open0 is not None:
                prev_b = beamable[open0][2].beams.beamsList[0]
                if prev_b.type == "start":
                    _clear_note_beams_from(beamable[open0][2], 0)
                elif prev_b.type == "continue":
                    prev_b.type = "stop"
                open0 = None
            continue
        t0 = bl[0].type
        if t0 == "partial":
            _clear_note_beams_from(obj, 0)
            if open0 is not None:
                prev_b = beamable[open0][2].beams.beamsList[0]
                if prev_b.type == "start":
                    _clear_note_beams_from(beamable[open0][2], 0)
                elif prev_b.type == "continue":
                    prev_b.type = "stop"
                open0 = None
        elif t0 == "start":
            if open0 is not None:
                prev_b = beamable[open0][2].beams.beamsList[0]
                if prev_b.type == "start":
                    _clear_note_beams_from(beamable[open0][2], 0)
                elif prev_b.type == "continue":
                    prev_b.type = "stop"
            open0 = idx_e
        elif t0 == "continue":
            if open0 is None:
                bl[0].type = "start"
            open0 = idx_e
        elif t0 == "stop":
            if open0 is None:
                _clear_note_beams_from(obj, 0)
            open0 = None
    if open0 is not None:
        last_b = beamable[open0][2].beams.beamsList[0]
        if last_b.type == "start":
            _clear_note_beams_from(beamable[open0][2], 0)
        elif last_b.type == "continue":
            last_b.type = "stop"

    # 2) Inner levels (lv_idx >= 1): truncate if parent level is missing/partial,
    #    and never span across a level-0 group boundary.
    max_levels = max((len(obj.beams.beamsList) for _, _, obj, _, _ in beamable), default=0)
    for lv_idx in range(1, max_levels):
        open_pos: int | None = None
        for idx_e, (_sx, _ev, obj, _ml, _sd) in enumerate(beamable):
            bl = obj.beams.beamsList
            if lv_idx - 1 >= len(bl) or bl[lv_idx - 1].type == "partial":
                if lv_idx < len(bl):
                    _clear_note_beams_from(obj, lv_idx)
                    bl = obj.beams.beamsList
            lv0_starts_new = (len(bl) > 0 and bl[0].type == "start")
            if lv0_starts_new and open_pos is not None:
                prev_bl = beamable[open_pos][2].beams.beamsList[lv_idx]
                if prev_bl.type == "start":
                    prev_bl.type = "partial"
                    prev_bl.direction = "right"
                elif prev_bl.type == "continue":
                    prev_bl.type = "stop"
                open_pos = None
            if lv_idx >= len(bl):
                if open_pos is not None:
                    prev_bl = beamable[open_pos][2].beams.beamsList[lv_idx]
                    if prev_bl.type == "start":
                        prev_bl.type = "partial"
                        prev_bl.direction = "right"
                    elif prev_bl.type == "continue":
                        prev_bl.type = "stop"
                    open_pos = None
                continue
            cur_b = bl[lv_idx]
            if cur_b.type == "start":
                if open_pos is not None:
                    prev_bl = beamable[open_pos][2].beams.beamsList[lv_idx]
                    if prev_bl.type == "start":
                        prev_bl.type = "partial"
                        prev_bl.direction = "right"
                    elif prev_bl.type == "continue":
                        prev_bl.type = "stop"
                open_pos = idx_e
            elif cur_b.type == "continue":
                if open_pos is None:
                    cur_b.type = "start"
                open_pos = idx_e
            elif cur_b.type == "stop":
                if open_pos is None:
                    cur_b.type = "partial"
                    cur_b.direction = "left"
                open_pos = None
            elif cur_b.type == "partial":
                if open_pos is not None:
                    prev_bl = beamable[open_pos][2].beams.beamsList[lv_idx]
                    if prev_bl.type == "start":
                        prev_bl.type = "partial"
                        prev_bl.direction = "right"
                    elif prev_bl.type == "continue":
                        prev_bl.type = "stop"
                    open_pos = None
            # Close inner span cleanly if parent level-0 group ends here
            if len(bl) > 0 and bl[0].type == "stop" and open_pos is not None:
                cur_bl = beamable[open_pos][2].beams.beamsList[lv_idx]
                if cur_bl.type == "start":
                    cur_bl.type = "partial"
                    cur_bl.direction = "left"
                elif cur_bl.type == "continue":
                    cur_bl.type = "stop"
                open_pos = None
        if open_pos is not None:
            last_b = beamable[open_pos][2].beams.beamsList[lv_idx]
            if last_b.type == "start":
                last_b.type = "partial"
                last_b.direction = "right"
            elif last_b.type == "continue":
                last_b.type = "stop"

    # 3) Harmonize stemDirection within each contiguous level-0 beam run
    grp_idxs: list[int] = []

    def _flush_grp(idxs: list[int]) -> None:
        if len(idxs) < 2:
            return
        n_up = sum(1 for gi in idxs if beamable[gi][4] == "up" or span_dir_hints.get(gi) == "up")
        n_dn = sum(1 for gi in idxs if beamable[gi][4] == "down" or span_dir_hints.get(gi) == "down")
        if n_up > n_dn:
            tgt = "up"
        elif n_dn > n_up:
            tgt = "down"
        else:
            return
        for gi in idxs:
            if getattr(beamable[gi][2], "stemDirection", None) in (None, "", "unspecified"):
                beamable[gi][2].stemDirection = tgt

    for idx_e, (_sx, _ev, obj, _ml, _sd) in enumerate(beamable):
        bl = obj.beams.beamsList
        if not bl:
            _flush_grp(grp_idxs)
            grp_idxs = []
            continue
        t0 = bl[0].type
        if t0 == "start":
            _flush_grp(grp_idxs)
            grp_idxs = [idx_e]
        elif t0 == "continue":
            grp_idxs.append(idx_e)
        elif t0 == "stop":
            grp_idxs.append(idx_e)
            _flush_grp(grp_idxs)
            grp_idxs = []
        else:
            _flush_grp(grp_idxs)
            grp_idxs = []
    _flush_grp(grp_idxs)
    return any(len(obj.beams.beamsList) > 0 for _, _, obj, _, _ in beamable)


def _cluster_stem_anchors(
    local_stems: list[tuple[float, float, float]] | None,
    mx1: float,
    mx2: float,
    yt: float,
    yb: float,
    d: float,
) -> list[tuple[float, float, float]]:
    if not local_stems:
        return []
    filt = [
        (float(cx), float(y1), float(y2))
        for cx, y1, y2 in local_stems
        if mx1 - 0.5 * d <= float(cx) <= mx2 + 0.5 * d
        and float(y2) >= yt - 6.0 * d
        and float(y1) <= yb + 6.0 * d
    ]
    if not filt:
        return []
    filt.sort(key=lambda t: t[0])
    clusters: list[list[tuple[float, float, float]]] = [[filt[0]]]
    for item in filt[1:]:
        if abs(item[0] - clusters[-1][-1][0]) <= 0.40 * d:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    anchors: list[tuple[float, float, float]] = []
    for cl in clusters:
        cx_avg = sum(t[0] for t in cl) / float(len(cl))
        y1_min = min(t[1] for t in cl)
        y2_max = max(t[2] for t in cl)
        anchors.append((cx_avg, y1_min, y2_max))
    return anchors


def _infer_stem_dir_from_polys(
    sx: float,
    sy1: float,
    sy2: float,
    local_polys: list[dict],
    d: float,
) -> str:
    hits_y: list[float] = []
    for bp in local_polys:
        if not (float(bp["x1"]) - 0.40 * d <= sx <= float(bp["x2"]) + 0.40 * d):
            continue
        yh = beam_y_at_x(bp, sx)
        if sy1 - 0.70 * d <= yh <= sy2 + 0.70 * d:
            hits_y.append(yh)
    if not hits_y:
        return "none"
    mid_s = 0.5 * (sy1 + sy2)
    return "up" if (sum(hits_y) / float(len(hits_y))) <= mid_s else "down"


def _stem_beam_signature(
    sx: float,
    sy1: float,
    sy2: float,
    local_polys: list[dict],
    d: float,
) -> tuple[int, int, str]:
    """Return `(obs_full_lv, obs_tot_lv, sdir)` for one stem intersecting `local_polys`."""
    hits: list[tuple[float, dict, int]] = []
    hits_y: list[float] = []
    for bi, bp in enumerate(local_polys):
        if not (float(bp["x1"]) - 0.40 * d <= sx <= float(bp["x2"]) + 0.40 * d):
            continue
        yh = beam_y_at_x(bp, sx)
        if sy1 - 0.70 * d <= yh <= sy2 + 0.70 * d:
            hits.append((yh, bp, bi))
            hits_y.append(yh)
    if not hits:
        return 0, 0, "none"
    uniq = _dedup_stem_beam_hits(hits, d)
    obs_tot = min(4, len(uniq))
    obs_full = min(4, sum(1 for _yh, bp, _bi in uniq if bp.get("cls") == "beam_full"))
    mid_s = 0.5 * (sy1 + sy2)
    sdir = "up" if (sum(hits_y) / float(len(hits_y))) <= mid_s else "down"
    return obs_full, obs_tot, sdir


def _pair_beam_score(exp_lv: int, obs_tot: int, exp_xn: float, obs_xn: float) -> float:
    if exp_lv == obs_tot:
        base = 5.0 if exp_lv >= 2 else (3.5 if exp_lv == 1 else 2.5)
    elif exp_lv >= 1 and obs_tot >= 1 and abs(exp_lv - obs_tot) == 1:
        base = 1.2
    elif exp_lv >= 1 and obs_tot >= 1:
        base = 0.4
    elif (exp_lv == 0) != (obs_tot == 0):
        base = -3.0
    else:
        base = 0.0
    return base - 1.8 * abs(exp_xn - obs_xn)


def _dp_align_notes_to_anchors(
    exp_lvs: list[int],
    exp_xns: list[float],
    obs_tots: list[int],
    obs_xns: list[float],
    skip_note_pen: float = -1.2,
    skip_anchor_pen: float = -0.4,
) -> dict[int, int]:
    """Needleman-Wunsch monotonic sequence alignment from notes (0..M-1) to stem anchors (0..N-1)."""
    M = len(exp_lvs)
    N = len(obs_tots)
    if M == 0 or N == 0:
        return {}
    dp = [[-1e18] * (N + 1) for _ in range(M + 1)]
    bt = [[0] * (N + 1) for _ in range(M + 1)]  # 1=diag, 2=up(skip note), 3=left(skip anchor)
    dp[0][0] = 0.0
    for i in range(1, M + 1):
        dp[i][0] = dp[i - 1][0] + skip_note_pen
        bt[i][0] = 2
    for j in range(1, N + 1):
        dp[0][j] = dp[0][j - 1] + skip_anchor_pen
        bt[0][j] = 3

    for i in range(1, M + 1):
        el = exp_lvs[i - 1]
        ex = exp_xns[i - 1]
        for j in range(1, N + 1):
            sc_m = dp[i - 1][j - 1] + _pair_beam_score(el, obs_tots[j - 1], ex, obs_xns[j - 1])
            sc_u = dp[i - 1][j] + skip_note_pen
            sc_l = dp[i][j - 1] + skip_anchor_pen
            if sc_m >= sc_u and sc_m >= sc_l:
                dp[i][j] = sc_m
                bt[i][j] = 1
            elif sc_u >= sc_l:
                dp[i][j] = sc_u
                bt[i][j] = 2
            else:
                dp[i][j] = sc_l
                bt[i][j] = 3

    matches: dict[int, int] = {}
    i, j = M, N
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1:
            ni, aj = i - 1, j - 1
            s_pair = _pair_beam_score(exp_lvs[ni], obs_tots[aj], exp_xns[ni], obs_xns[aj])
            # Reject clearly mismatched beamed-note -> unbeamed-stem pairings
            if not (exp_lvs[ni] >= 1 and obs_tots[aj] == 0 and s_pair < 0.0):
                matches[ni] = aj
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    return matches


def apply_parallelogram_beams_to_swapped_measure(
    m_obj,
    mx1: float,
    mx2: float,
    st_geom: dict,
    beam_polys: list[dict],
    hdr_end_x: float | None = None,
    local_stems: list[tuple[float, float, float]] | None = None,
) -> int:
    """Apply 1:1 original parallelogram beam grouping onto a Hybrid (v2/v2.5) swapped Measure."""
    if not beam_polys or m_obj is None:
        return 0
    d = max(4.0, float(st_geom["d_staff"]))
    yt, yb = float(st_geom["y_top"]), float(st_geom["y_bottom"])
    local_polys = [
        b for b in beam_polys
        if float(b["x2"]) >= mx1 - 0.5 * d and float(b["x1"]) <= mx2 + 0.5 * d
        and max(float(b["y1"]), float(b["y2"])) >= yt - 5.0 * d
        and min(float(b["y1"]), float(b["y2"])) <= yb + 5.0 * d
    ]
    if not local_polys:
        return 0
    local_polys = _merge_collinear_beams(local_polys, d)

    if hdr_end_x is not None and mx1 < hdr_end_x < mx2 - 1.5 * d:
        c1 = float(hdr_end_x) + 1.0 * d
    else:
        c1 = mx1 + 0.6 * d if (mx2 - mx1) > 2.5 * d else mx1
    c2 = max(c1 + 1.0, mx2 - 0.6 * d)
    span_x = max(1.0, c2 - c1)
    m_dur = max(0.25, float(m_obj.quarterLength) or 4.0)
    y_mid = 0.5 * (yt + yb)
    stem_anchors = _cluster_stem_anchors(local_stems, mx1, mx2, yt, yb, d)
    streams = list(m_obj.voices) if m_obj.voices else [m_obj]
    is_multi_voice = len(streams) >= 2
    applied_streams = 0
    for si_v, st_obj in enumerate(streams):
        st_notes = sorted(
            [el for el in st_obj.notes if not el.duration.isGrace],
            key=lambda el: float(el.offset),
        )
        # Whole/breve notes have no stems; exclude them when matching against stem anchors.
        stemmed_notes = [el for el in st_notes if float(el.duration.quarterLength) < 3.99]
        if not stemmed_notes:
            continue
        side_anchors = stem_anchors
        if is_multi_voice and stem_anchors:
            if si_v == 0:
                cand = [a for a in stem_anchors if 0.5 * (a[1] + a[2]) <= y_mid + 0.5 * d]
            else:
                cand = [a for a in stem_anchors if 0.5 * (a[1] + a[2]) >= y_mid - 0.5 * d]
            if len(cand) >= max(2, int(math.ceil(0.5 * len(stemmed_notes)))):
                side_anchors = cand

        exp_lvs = [_max_beam_levels_for_duration(el.duration) for el in stemmed_notes]
        exp_xns = [min(1.0, max(0.0, float(el.offset) / m_dur)) for el in stemmed_notes]
        sigs = [_stem_beam_signature(sx, sy1, sy2, local_polys, d) for sx, sy1, sy2 in side_anchors]
        obs_tots = [s[1] for s in sigs]
        obs_sdirs = [s[2] for s in sigs]
        obs_xns = [min(1.0, max(0.0, (a[0] - c1) / span_x)) for a in side_anchors]

        # Fast path only when counts match AND beam signatures agree strongly on the diagonal
        diag_ok = False
        if side_anchors and len(stemmed_notes) == len(side_anchors):
            agree = sum(
                1 for elv, otv in zip(exp_lvs, obs_tots)
                if elv == otv or (elv >= 1 and otv >= 1 and abs(elv - otv) <= 1)
            )
            diag_ok = (agree >= max(1, int(math.ceil(0.8 * len(stemmed_notes)))))

        ev_objs = []
        if diag_ok:
            for el, (sx, sy1, sy2), sdir in zip(stemmed_notes, side_anchors, obs_sdirs):
                ev_objs.append(({
                    "kind": "chord",
                    "x": sx,
                    "stem": {"cx": sx, "y1": sy1, "y2": sy2},
                    "stem_dir": sdir,
                    "noteheads": [{"cy": y_mid}],
                }, el))
        else:
            # Beam-signature monotonic Needleman-Wunsch DP alignment
            idx_map = _dp_align_notes_to_anchors(exp_lvs, exp_xns, obs_tots, obs_xns)
            matched: dict[int, tuple[float, float, float, str]] = {
                ni: (side_anchors[aj][0], side_anchors[aj][1], side_anchors[aj][2], obs_sdirs[aj])
                for ni, aj in idx_map.items()
            }
            matched_keys = sorted(matched.keys())
            for ni, el in enumerate(stemmed_notes):
                if ni in matched:
                    sx, sy1, sy2, sdir = matched[ni]
                    ev_objs.append(({
                        "kind": "chord",
                        "x": sx,
                        "stem": {"cx": sx, "y1": sy1, "y2": sy2},
                        "stem_dir": sdir,
                        "noteheads": [{"cy": y_mid}],
                    }, el))
                else:
                    left_k = max((k for k in matched_keys if k < ni), default=None)
                    right_k = min((k for k in matched_keys if k > ni), default=None)
                    off_i = float(el.offset)
                    if left_k is not None and right_k is not None:
                        lx, loff = matched[left_k][0], float(stemmed_notes[left_k].offset)
                        rx, roff = matched[right_k][0], float(stemmed_notes[right_k].offset)
                        if roff > loff + 1e-6:
                            frac = max(0.0, min(1.0, (off_i - loff) / (roff - loff)))
                        else:
                            frac = (ni - left_k) / float(right_k - left_k)
                        x_est = lx + frac * (rx - lx)
                    elif left_k is not None:
                        lx, loff = matched[left_k][0], float(stemmed_notes[left_k].offset)
                        span_off = max(1e-6, m_dur - loff)
                        x_est = lx + max(0.0, min(1.0, (off_i - loff) / span_off)) * (c2 - lx)
                    elif right_k is not None:
                        rx, roff = matched[right_k][0], float(stemmed_notes[right_k].offset)
                        span_off = max(1e-6, roff)
                        x_est = c1 + max(0.0, min(1.0, off_i / span_off)) * (rx - c1)
                    else:
                        x_est = c1 + span_x * min(1.0, off_i / m_dur)
                    ev_objs.append(({
                        "kind": "chord",
                        "x": x_est,
                        "stem": None,
                        "stem_dir": "none",
                        "noteheads": [{"cy": y_mid}],
                    }, el))
        if apply_parallelogram_beams_to_events(ev_objs, local_polys, d):
            applied_streams += 1
    return applied_streams

