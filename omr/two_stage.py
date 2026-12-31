"""omr.two_stage — 两级高分辨率检测 + 接缝感知合并 + MusicXML 重建管线。

架构:
- Stage 1 (全页模型, imgsz=640): 检测整页 staff / brace / 跨半页 hairpin / slur, 切成重叠单系统条带;
- Stage 2 (系统级高清模型, imgsz=800/960): 在高清单系统条带上检测全部小符号(音符头/升降号/附点/三连音/力度…);
- 接缝感知合并: 剔除内部切边 15px 内的残缺框 + 类内 IoU NMS + 保留 Stage 1 未切割的 staff/brace;
- 重建输出: 送入 omr.reconstruct 输出标准 MusicXML (+ manifest.json)。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from omr.io import imread_gray
from omr.reconstruct import reconstruct_score, write_musicxml_safe

STAGE1_KEEP_WHOLE = {"staff", "brace"}

PRESETS = {
    "fast": 768,
    "balanced": 1024,
    "ultra": 1280,
}


def _group_staves_into_systems(staff_boxes: list[dict]):
    if not staff_boxes:
        return []
    hs = sorted(max(1.0, b["y2"] - b["y1"]) for b in staff_boxes)
    med_h = hs[len(hs) // 2]
    sb = sorted(staff_boxes, key=lambda b: b["y1"])
    groups = [[sb[0]]]
    for b in sb[1:]:
        prev_y2 = max(x["y2"] for x in groups[-1])
        if b["y1"] - prev_y2 <= 2.2 * med_h:
            groups[-1].append(b)
        else:
            groups.append([b])
    return [(g, med_h) for g in groups]


def _make_tiles(H: int, W: int, staff_boxes: list[dict]):
    """生成重叠条带 [(tx1, ty1, tx2, ty2, is_left_edge, is_right_edge)]。

    - 1~2 行谱表系统: 保持与训练一致的整系统裁剪 `[sy1-2.0h, sy2+2.2h]`;
    - >=3 行高系统 (声乐+钢琴/四重奏/合唱): 自动切为重叠双谱表纵向子带, 保证 1024px 密度不稀释。
    """
    systems = _group_staves_into_systems(staff_boxes)
    tiles = []
    for grp, med_h in systems:
        if len(grp) >= 3:
            grp_s = sorted(grp, key=lambda b: b["y1"])
            y_bands = [
                (
                    max(0, int(round(min(grp_s[i]["y1"], grp_s[i + 1]["y1"]) - 1.8 * med_h))),
                    min(H, int(round(max(grp_s[i]["y2"], grp_s[i + 1]["y2"]) + 2.0 * med_h))),
                )
                for i in range(len(grp_s) - 1)
            ]
        else:
            sy1 = min(b["y1"] for b in grp)
            sy2 = max(b["y2"] for b in grp)
            y_bands = [
                (
                    max(0, int(round(sy1 - 2.0 * med_h))),
                    min(H, int(round(sy2 + 2.2 * med_h))),
                )
            ]
        if W > 2800:
            xs = [
                (0, int(round(W * 0.40)), True, False),
                (int(round(W * 0.30)), int(round(W * 0.70)), False, False),
                (int(round(W * 0.60)), W, False, True),
            ]
        else:
            xs = [
                (0, min(W, int(round(W * 0.58))), True, False),
                (max(0, int(round(W * 0.42))), W, False, True),
            ]
        for ty1, ty2 in y_bands:
            if ty2 - ty1 < 40:
                continue
            for tx1, tx2, l_edge, r_edge in xs:
                if tx2 - tx1 >= 100:
                    tiles.append((tx1, ty1, tx2, ty2, l_edge, r_edge))
    return tiles


def _box_iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def _nms_boxes(dets: list[dict], iou_thr: float = 0.45) -> list[dict]:
    if len(dets) <= 1:
        return dets
    try:
        import torch
        from torchvision.ops import nms as tv_nms
        boxes = torch.tensor(
            [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in dets],
            dtype=torch.float32,
        )
        scores = torch.tensor([d["conf"] for d in dets], dtype=torch.float32)
        keep_idx = tv_nms(boxes, scores, float(iou_thr)).tolist()
        return [dets[i] for i in keep_idx]
    except Exception:
        dets_s = sorted(dets, key=lambda d: -d["conf"])
        kept = []
        for cand in dets_s:
            if any(_box_iou(cand, k) > iou_thr for k in kept):
                continue
            kept.append(cand)
        return kept


def _merge_seam_hairpins(boxes: list[dict], W: int) -> list[dict]:
    """合并跨越半页接缝被切开的同类 hairpin 框。"""
    if len(boxes) <= 1:
        return boxes
    cur = [dict(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        nxt = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            a = cur[i]
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                b = cur[j]
                if a["cls"] != b["cls"]:
                    continue
                cy_a = 0.5 * (a["y1"] + a["y2"])
                cy_b = 0.5 * (b["y1"] + b["y2"])
                max_h = max(a["y2"] - a["y1"], b["y2"] - b["y1"], 12.0)
                if abs(cy_a - cy_b) > 1.2 * max_h:
                    continue
                if min(a["x2"], b["x2"]) < max(a["x1"], b["x1"]) - 25.0:
                    continue
                near_seam = any(
                    0.25 * W <= x <= 0.75 * W
                    for x in (a["x1"], a["x2"], b["x1"], b["x2"])
                )
                if not near_seam:
                    continue
                a = {
                    "cls": a["cls"],
                    "x1": min(a["x1"], b["x1"]),
                    "y1": min(a["y1"], b["y1"]),
                    "x2": max(a["x2"], b["x2"]),
                    "y2": max(a["y2"], b["y2"]),
                    "conf": max(a["conf"], b["conf"]),
                }
                used[j] = True
                changed = True
            nxt.append(a)
        cur = nxt
    return cur


def detect_two_stage(
    gray: np.ndarray,
    full_model,
    tile_model,
    stage1_imgsz: int = 640,
    stage2_imgsz: int = 1024,
    preset: str | None = None,
    target_staff_h: float = 86.0,
    conf: float = 0.25,
    dyn_conf: float = 0.12,
    seam_margin: int = 15,
    max_det: int = 1500,
) -> list[dict]:
    """执行两级高分辨率检测并返回合并后的整页像素坐标检测框列表。

    支持:
    - preset ∈ {'fast': 768, 'balanced': 1024, 'ultra': 1280} 速度/精度档位切换;
    - target_staff_h: 扫描件/拍照图 DPI 不固定时, 按 Stage-1 检出的中位谱表高度自动等比缩放切片。
    """
    if preset and preset in PRESETS:
        stage2_imgsz = PRESETS[preset]
    H, W = gray.shape
    img3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
    min_conf = min(conf, dyn_conf)

    # Stage 1: 全页检测
    r1 = full_model.predict(img3, conf=min_conf, imgsz=stage1_imgsz,
                            verbose=False, max_det=max_det)[0]
    s1_dets = []
    for b in r1.boxes:
        cname = r1.names[int(b.cls[0])]
        cf = float(b.conf[0])
        if cname.startswith("dynamic") and "Hairpin" not in cname:
            if cf < dyn_conf:
                continue
        elif cf < conf:
            continue
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        s1_dets.append({"cls": cname, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": cf})

    staff_boxes = [d for d in s1_dets if d["cls"] == "staff"]
    brace_boxes = [d for d in s1_dets if d["cls"] == "brace"]
    whole_hairpins = [d for d in s1_dets if "Hairpin" in d["cls"]]

    # 无 staff 检出时直接回退 Stage 1 全页结果
    if not staff_boxes:
        return s1_dets

    tiles = _make_tiles(H, W, staff_boxes)
    if not tiles:
        return s1_dets

    # Stage 2: 高清重叠条带检测
    merged_by_cls: dict[str, list[dict]] = defaultdict(list)
    for d in _nms_boxes(staff_boxes, 0.45):
        merged_by_cls["staff"].append(d)
    for d in _nms_boxes(brace_boxes, 0.45):
        merged_by_cls["brace"].append(d)

    # 扫描件自适应尺度归一化: 按 Stage-1 实测谱表高度对齐到 300DPI 标准 (~86px)
    hs = sorted(max(1.0, b["y2"] - b["y1"]) for b in staff_boxes)
    med_h = hs[len(hs) // 2] if hs else target_staff_h
    tile_scale = 1.0
    if target_staff_h > 0 and med_h > 0 and (med_h < target_staff_h * 0.78 or med_h > target_staff_h * 1.25):
        tile_scale = max(0.5, min(2.0, target_staff_h / med_h))

    for tx1, ty1, tx2, ty2, l_edge, r_edge in tiles:
        crop = img3[ty1:ty2, tx1:tx2]
        tw_orig = tx2 - tx1
        if tile_scale != 1.0:
            inp = cv2.resize(
                crop, None, fx=tile_scale, fy=tile_scale,
                interpolation=cv2.INTER_CUBIC if tile_scale > 1.0 else cv2.INTER_AREA,
            )
        else:
            inp = crop
        r2 = tile_model.predict(inp, conf=min_conf, imgsz=stage2_imgsz,
                                verbose=False, max_det=max_det)[0]
        for b in r2.boxes:
            cname = r2.names[int(b.cls[0])]
            if cname in STAGE1_KEEP_WHOLE:
                continue
            cf = float(b.conf[0])
            if cname.startswith("dynamic") and "Hairpin" not in cname:
                if cf < dyn_conf:
                    continue
            elif cf < conf:
                continue
            x1, y1, x2, y2 = (v / tile_scale for v in b.xyxy[0].tolist())
            cx_local = 0.5 * (x1 + x2)
            # 接缝感知过滤: 丢弃贴近内部切边的边缘残缺框(重叠邻块会完整检出它)
            if not l_edge and cx_local < seam_margin and "Hairpin" not in cname and cname != "slur":
                continue
            if not r_edge and cx_local > tw_orig - seam_margin and "Hairpin" not in cname and cname != "slur":
                continue
            merged_by_cls[cname].append({
                "cls": cname,
                "x1": x1 + tx1, "y1": y1 + ty1,
                "x2": x2 + tx1, "y2": y2 + ty1,
                "conf": cf,
            })

    # 将 Stage 1 的完整长 hairpin 也加入候选合并
    for h in whole_hairpins:
        merged_by_cls[h["cls"]].append(h)

    # 类内 NMS + 接缝 hairpin 合并 + 力度字母类间 NMS
    out = []
    dyn_letters = []
    for cname, lst in merged_by_cls.items():
        if cname in ("dynamicCrescendoHairpin", "dynamicDiminuendoHairpin"):
            lst = _merge_seam_hairpins(lst, W)
        is_dyn_letter = cname.startswith("dynamic") and "Hairpin" not in cname
        nmsed = _nms_boxes(lst, iou_thr=0.55 if is_dyn_letter else 0.45)
        if is_dyn_letter:
            dyn_letters.extend(nmsed)
        else:
            out.extend(nmsed)
    out.extend(_nms_boxes(dyn_letters, iou_thr=0.50))
    return out


def recognize_two_stage_to_musicxml(
    image_path: str | Path,
    out_mxl: str | Path,
    full_weights: str | Path,
    tile_weights: str | Path,
    stage1_imgsz: int = 640,
    stage2_imgsz: int = 1024,
    conf: float = 0.25,
    dyn_conf: float = 0.12,
    initial_state: dict | None = None,
    vector_hints: dict | None = None,
) -> dict:
    from ultralytics import YOLO
    gray = imread_gray(image_path)
    if gray is None:
        raise ValueError(f"无法读取图像: {image_path}")
    full_model = YOLO(str(full_weights))
    tile_model = YOLO(str(tile_weights))
    dets = detect_two_stage(
        gray, full_model, tile_model,
        stage1_imgsz=stage1_imgsz, stage2_imgsz=stage2_imgsz,
        conf=conf, dyn_conf=dyn_conf,
    )
    score, diag = reconstruct_score(gray, dets, initial_state=initial_state, vector_hints=vector_hints)
    out = write_musicxml_safe(score, out_mxl)
    diag["n_dets"] = len(dets)
    diag["musicxml"] = str(out)
    return diag


def recognize_pages_two_stage(
    image_paths: list[str | Path],
    out_dir: str | Path,
    full_weights: str | Path,
    tile_weights: str | Path,
    stage1_imgsz: int = 640,
    stage2_imgsz: int = 1024,
    conf: float = 0.25,
    dyn_conf: float = 0.12,
    vector_hints_per_page: list[dict | None] | None = None,
) -> list[dict]:
    """多页连续识别，自动跨页继承拍号/调号/谱号状态。"""
    from ultralytics import YOLO
    full_model = YOLO(str(full_weights))
    tile_model = YOLO(str(tile_weights))
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    prev_state = None
    results = []
    for idx, p in enumerate(image_paths):
        ip = Path(p)
        gray = imread_gray(ip)
        if gray is None:
            raise ValueError(f"无法读取图像: {ip}")
        vh = vector_hints_per_page[idx] if (vector_hints_per_page and idx < len(vector_hints_per_page)) else None
        dets = detect_two_stage(
            gray, full_model, tile_model,
            stage1_imgsz=stage1_imgsz, stage2_imgsz=stage2_imgsz,
            conf=conf, dyn_conf=dyn_conf,
        )
        score, diag = reconstruct_score(gray, dets, initial_state=prev_state, vector_hints=vh)
        prev_state = diag.get("final_state")
        out_xml = write_musicxml_safe(score, out_d / f"{ip.stem}.musicxml")
        diag["n_dets"] = len(dets)
        diag["musicxml"] = str(out_xml)
        results.append(diag)
    return results


def recognize_pdf_to_musicxml(
    pdf_path: str | Path,
    out_mxl: str | Path,
    full_weights: str | Path,
    tile_weights: str | Path,
    dpi: int = 300,
    stage1_imgsz: int = 640,
    stage2_imgsz: int = 1024,
    conf: float = 0.25,
    dyn_conf: float = 0.12,
) -> dict:
    """矢量 PDF 双通道识别（PyMuPDF 连续灰度 + 精确矢量谱线/小节线 + 两级 YOLO + 跨页合并 MusicXML）。"""
    from music21 import stream as m21stream
    from ultralytics import YOLO
    from omr.vector_pdf import extract_pdf_pages_with_vectors

    pages = extract_pdf_pages_with_vectors(pdf_path, dpi=dpi)
    if not pages:
        raise ValueError(f"PDF 无页面: {pdf_path}")

    full_model = YOLO(str(full_weights))
    tile_model = YOLO(str(tile_weights))

    merged_parts: list[m21stream.Part] = []
    single_page_score = None
    prev_state = None
    page_beat_offset = 0.0
    per_page_vector = []
    total_notes = 0
    total_dyns = 0
    total_hps = 0
    total_measures = 0

    for pg_idx, pg in enumerate(pages):
        gray = pg["gray"]
        vh = pg["vector_hints"]
        dets = detect_two_stage(
            gray, full_model, tile_model,
            stage1_imgsz=stage1_imgsz, stage2_imgsz=stage2_imgsz,
            conf=conf, dyn_conf=dyn_conf,
        )
        sc, diag = reconstruct_score(gray, dets, initial_state=prev_state, vector_hints=vh)
        prev_state = diag.get("final_state")
        per_page_vector.append({
            "page": pg["page_num"],
            "is_vector": bool(vh.get("is_vector")),
            "vector_staves": len(vh.get("staves", [])),
            "vector_barlines": len(vh.get("barlines", [])),
            "notes": diag.get("notes", 0),
        })
        total_notes += diag.get("notes", 0)
        total_dyns += diag.get("dynamics", 0)
        total_hps += diag.get("hairpins", 0)
        total_measures += diag.get("measures", 0)

        if len(pages) == 1:
            single_page_score = sc
            continue

        sc_parts = list(sc.parts)
        while len(merged_parts) < len(sc_parts):
            np_part = m21stream.Part(id=f"P{len(merged_parts) + 1}")
            np_part.partName = f"Staff {len(merged_parts) + 1}"
            merged_parts.append(np_part)
        part_ms = [list(p.getElementsByClass(m21stream.Measure)) for p in sc_parts]
        n_ms_page = max((len(ms) for ms in part_ms), default=0)
        meas_starts = [
            max((float(ms[mi].offset) for ms in part_ms if mi < len(ms)), default=0.0)
            for mi in range(n_ms_page)
        ]
        offset_m = max((len(list(mp.getElementsByClass(m21stream.Measure))) for mp in merged_parts), default=0)
        for pi, ms in enumerate(part_ms):
            for mi, m in enumerate(ms):
                if pi == 0 and pg_idx > 0 and mi == 0:
                    from music21 import layout as m21layout
                    m.insert(0.0, m21layout.PageLayout(isNew=True))
                m.number = offset_m + (m.number or (mi + 1))
                merged_parts[pi].insert(page_beat_offset + meas_starts[mi], m)
        page_span = max((float(p.highestTime) for p in sc_parts), default=0.0)
        page_beat_offset += page_span

    if single_page_score is not None:
        merged = single_page_score
    else:
        merged = m21stream.Score()
        for p in merged_parts:
            merged.insert(0, p)

    out = write_musicxml_safe(merged, out_mxl)

    return {
        "n_pages": len(pages),
        "vector_pages": sum(1 for x in per_page_vector if x["is_vector"]),
        "measures": total_measures,
        "notes": total_notes,
        "dynamics": total_dyns,
        "hairpins": total_hps,
        "per_page_vector": per_page_vector,
        "musicxml": str(out),
    }
