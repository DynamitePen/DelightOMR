"""build_beam_obb_dataset.py — 零人工标注 Verovio SVG 平行四边形符杠数据集工厂 (YOLOv8-OBB)。

输出类别:
  0: beam_full  (跨 >=2 根符干的主/次级连续符杠)
  1: beam_hook  (附点/细碎短半杠 fractional beam hook)

特性:
- 严守 dataset_v3 active train / forever_test 曲目级零泄漏 + evaluator_lock 排除;
- 直接解析 Verovio SVG <g class="beam"> 下的精确 <polygon points="..."/> 四角坐标(严格竖直端边平行四边形!);
- 使用与 omr/two_stage.py 完全一致的 _make_tiles() 切分方式，直接对齐 Stage-2 1024px 推理尺度;
- 保留 10% 零符杠负样本瓦片，防止无符杠小节误检;
- 生成 D:/omr_data/beam_obb_v1/debug_overlay.png 供肉眼核验像素级对齐精度!
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.two_stage import _make_tiles  # noqa: E402
from scripts.audit_lock import HARD_EXCLUDED_SUBSTRINGS  # noqa: E402
from scripts.build_v2_measures import _collect_active_pieces, _sample_stratified  # noqa: E402
from scripts.cycle_manager import CYCLES_DIR, _load_state  # noqa: E402

OUT_ROOT = Path(rstr(DATA_ROOT / "beam_obb_v1"))
_PATH_LINE_RE = re.compile(r"M\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*L\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_TRANS_RE = re.compile(r"translate\(\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*\)")
_PT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")


def _parse_svg_page(svg: str, img_h: int, img_w: int):
    """Extract staff boxes & exact parallelogram beam polygons (with full/hook class) in pixel coords."""
    root = ET.fromstring(svg)
    vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, float(img_w), float(img_h)
    tx, ty = 0.0, 0.0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        cls = el.attrib.get("class", "")
        if tag == "svg" and el is not root and "viewBox" in el.attrib:
            vals = [float(v) for v in el.attrib["viewBox"].replace(",", " ").split()]
            if len(vals) == 4:
                vb_x, vb_y, vb_w, vb_h = vals
        elif cls == "page-margin" and "transform" in el.attrib:
            m = _TRANS_RE.search(el.attrib["transform"])
            if m:
                tx, ty = float(m.group(1)), float(m.group(2))
            break

    sx = img_w / max(vb_w, 1.0)
    sy = img_h / max(vb_h, 1.0)

    def _to_px(px_s: float, py_s: float) -> tuple[float, float]:
        return (px_s + tx - vb_x) * sx, (py_s + ty - vb_y) * sy

    # 1. Extract per-system staff boxes for exact two_stage._make_tiles parity
    staff_boxes: list[dict] = []
    d_samples: list[float] = []
    for el in root.iter():
        if el.attrib.get("class") != "staff":
            continue
        xs: list[float] = []
        ys: list[float] = []
        for ch in el:
            if ch.tag.split("}")[-1] != "path":
                continue
            mm = _PATH_LINE_RE.fullmatch(ch.attrib.get("d", "").strip())
            if not mm:
                continue
            x1s, y1s, x2s, y2s = map(float, mm.groups())
            if abs(y2s - y1s) <= 2.0 and abs(x2s - x1s) >= 20.0:
                p1x, p1y = _to_px(x1s, y1s)
                p2x, p2y = _to_px(x2s, y2s)
                xs.extend((p1x, p2x))
                ys.append(0.5 * (p1y + p2y))
        if len(ys) < 5 or not xs:
            continue
        ys.sort()
        y_top, y_bot = ys[0], ys[-1]
        d_px = (y_bot - y_top) / 4.0
        if d_px <= 1.5:
            continue
        d_samples.append(d_px)
        staff_boxes.append({"x1": min(xs), "y1": y_top, "x2": max(xs), "y2": y_bot})

    if not staff_boxes:
        return [], []
    # Merge measure-level staff boxes into continuous system-level staff rows (same y)
    staff_boxes.sort(key=lambda b: b["y1"])
    d_med = float(np.median(d_samples))
    merged_staves: list[dict] = []
    for b in staff_boxes:
        if merged_staves and abs(b["y1"] - merged_staves[-1]["y1"]) <= 0.8 * d_med:
            m = merged_staves[-1]
            m["x1"] = min(m["x1"], b["x1"])
            m["x2"] = max(m["x2"], b["x2"])
            m["y1"] = min(m["y1"], b["y1"])
            m["y2"] = max(m["y2"], b["y2"])
        else:
            merged_staves.append(dict(b))

    # 2. Extract exact <polygon> beam parallelograms inside every <g class="beam">
    beams: list[dict] = []
    for el in root.iter():
        if el.attrib.get("class") != "beam":
            continue
        # Collect unique stem x positions belonging to this beam group
        stem_xs: list[float] = []
        for sub in el.iter():
            if sub.attrib.get("class") == "stem":
                for p_el in sub:
                    if p_el.tag.split("}")[-1] == "path":
                        mm = _PATH_LINE_RE.search(p_el.attrib.get("d", ""))
                        if mm:
                            sx_px, _sy_px = _to_px(float(mm.group(1)), float(mm.group(2)))
                            if not any(abs(sx_px - ox) <= 2.0 for ox in stem_xs):
                                stem_xs.append(sx_px)

        for ch in el:
            if ch.tag.split("}")[-1] != "polygon":
                continue
            pts_raw = _PT_RE.findall(ch.attrib.get("points", ""))
            if len(pts_raw) != 4:
                continue
            pts = [_to_px(float(x), float(y)) for x, y in pts_raw]
            xs_p = [p[0] for p in pts]
            ys_p = [p[1] for p in pts]
            bw = max(xs_p) - min(xs_p)
            bh = max(ys_p) - min(ys_p)
            if bw < 4.0 or bh < 2.0:
                continue
            # Canonical vertical-sided parallelogram corners: (TL, TR, BR, BL)
            x_left = min(xs_p)
            x_right = max(xs_p)
            left_ys = sorted(p[1] for p in pts if p[0] - x_left <= x_right - p[0])
            right_ys = sorted(p[1] for p in pts if p[0] - x_left > x_right - p[0])
            if len(left_ys) != 2 or len(right_ys) != 2:
                continue
            thick_l = left_ys[1] - left_ys[0]
            thick_r = right_ys[1] - right_ys[0]
            if thick_l < 1.5 or thick_r < 1.5:
                continue
            # Count distinct stems spanned by this beam polygon
            n_stems = sum(1 for sx_v in stem_xs if x_left - 0.35 * d_med <= sx_v <= x_right + 0.35 * d_med)
            cls_id = 0 if (n_stems >= 2 or bw >= 1.55 * d_med) else 1
            poly = [
                (x_left, left_ys[0]),
                (x_right, right_ys[0]),
                (x_right, right_ys[1]),
                (x_left, left_ys[1]),
            ]
            beams.append({"cls": cls_id, "poly": poly, "x1": x_left, "x2": x_right})
    return merged_staves, beams


def _clip_beam_to_tile(beam: dict, tx1: int, ty1: int, tx2: int, ty2: int):
    """Clip a vertical-sided parallelogram cleanly to tile [tx1, ty1, tx2, ty2]."""
    (x1, y1t), (x2, y2t), (_x2b, y2b), (_x1b, y1b) = beam["poly"]
    w_orig = max(1e-6, x2 - x1)
    nx1 = max(float(tx1), x1)
    nx2 = min(float(tx2), x2)
    nw = nx2 - nx1
    if nw < 6.0 or nw < 0.60 * w_orig:
        return None
    t_l = (nx1 - x1) / w_orig
    t_r = (nx2 - x1) / w_orig
    ny1t = y1t + (y2t - y1t) * t_l
    ny1b = y1b + (y2b - y1b) * t_l
    ny2t = y1t + (y2t - y1t) * t_r
    ny2b = y1b + (y2b - y1b) * t_r
    # Verify vertical extent lies inside tile
    if max(ny1b, ny2b) <= ty1 + 2.0 or min(ny1t, ny2t) >= ty2 - 2.0:
        return None
    tw = max(1.0, float(tx2 - tx1))
    th = max(1.0, float(ty2 - ty1))
    pts_n = [
        (max(0.0, min(1.0, (nx1 - tx1) / tw)), max(0.0, min(1.0, (ny1t - ty1) / th))),
        (max(0.0, min(1.0, (nx2 - tx1) / tw)), max(0.0, min(1.0, (ny2t - ty1) / th))),
        (max(0.0, min(1.0, (nx2 - tx1) / tw)), max(0.0, min(1.0, (ny2b - ty1) / th))),
        (max(0.0, min(1.0, (nx1 - tx1) / tw)), max(0.0, min(1.0, (ny1b - ty1) / th))),
    ]
    return beam["cls"], pts_n


def _process_one_piece(args_t: tuple[str, str, str, int, int]) -> tuple[str, dict, str | None]:
    pid, xml_str, split_name, max_pages, seed = args_t
    try:
        from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray

        rng = random.Random(f"{seed}:{pid}")
        xml_p = Path(xml_str)
        tk = make_toolkit(120)
        if not tk.loadFile(str(ensure_ascii(xml_p))):
            return pid, {}, "verovio load failed"

        n_pg = min(int(tk.getPageCount()), max_pages)
        img_dir = OUT_ROOT / "images" / split_name
        lbl_dir = OUT_ROOT / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        stats = {"tiles": 0, "neg_tiles": 0, "beam_full": 0, "beam_hook": 0, "best_overlay": None}
        for pno in range(1, n_pg + 1):
            svg = tk.renderToSVG(pno)
            if not svg:
                continue
            gray = svg_str_to_gray(svg)
            if gray is None or gray.size == 0:
                continue
            H, W = gray.shape
            staves, beams = _parse_svg_page(svg, H, W)
            if not staves:
                continue
            tiles = _make_tiles(H, W, staves)
            for ti, (tx1, ty1, tx2, ty2, _le, _re) in enumerate(tiles):
                labels: list[tuple[int, list[tuple[float, float]]]] = []
                for b in beams:
                    clipped = _clip_beam_to_tile(b, tx1, ty1, tx2, ty2)
                    if clipped is not None:
                        labels.append(clipped)
                if not labels:
                    # Keep 10% empty tiles as negatives
                    if rng.random() > 0.10:
                        continue
                    stats["neg_tiles"] += 1
                tile = gray[ty1:ty2, tx1:tx2]
                if tile.size == 0:
                    continue
                stem = f"{pid}_p{pno}_t{ti}"
                img_out = img_dir / f"{stem}.png"
                lbl_out = lbl_dir / f"{stem}.txt"
                cv2.imencode(".png", tile)[1].tofile(str(img_out))
                lines = []
                n_full = n_hook = 0
                for cid, pts_n in labels:
                    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts_n)
                    lines.append(f"{cid} {coords}")
                    if cid == 0:
                        n_full += 1
                    else:
                        n_hook += 1
                lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                stats["tiles"] += 1
                stats["beam_full"] += n_full
                stats["beam_hook"] += n_hook
                if split_name == "val" and n_hook >= 3 and n_full >= 12:
                    score = n_full + 3 * n_hook
                    if stats["best_overlay"] is None or score > stats["best_overlay"][0]:
                        stats["best_overlay"] = (score, str(img_out), str(lbl_out))
        return pid, stats, None
    except Exception as e:
        return pid, {}, str(e)[:120]


def _render_debug_overlay(img_path: str, lbl_path: str, out_path: Path) -> None:
    arr = np.fromfile(img_path, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    H, W = gray.shape
    for ln in Path(lbl_path).read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) != 9:
            continue
        cid = int(parts[0])
        pts = np.array(
            [[float(parts[1 + 2 * k]) * W, float(parts[2 + 2 * k]) * H] for k in range(4)],
            dtype=np.int32,
        )
        color = (0, 200, 0) if cid == 0 else (0, 140, 255)  # green=full, orange=hook
        cv2.polylines(bgr, [pts], isClosed=True, color=color, thickness=2)
    cv2.imencode(".png", bgr)[1].tofile(str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-pieces", type=int, default=360)
    ap.add_argument("--max-val-pieces", type=int, default=80)
    ap.add_argument("--max-pages", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    st = _load_state()
    tr_cdir = CYCLES_DIR / f"train_cycle_{st['train_cycle_idx']:02d}"
    tr_pieces = _collect_active_pieces(sorted(tr_cdir.glob("shard_*.txt")))
    va_pieces = _collect_active_pieces([CYCLES_DIR / "forever_test_all.txt"])

    # Hard exclude locked eval_pool substrings
    def _clean(d: dict[str, Path]) -> dict[str, Path]:
        return {
            pid: xp for pid, xp in d.items()
            if not any(h in pid.lower() for h in HARD_EXCLUDED_SUBSTRINGS)
        }

    tr_pieces = _clean(tr_pieces)
    va_pieces = _clean(va_pieces)
    assert not (set(tr_pieces) & set(va_pieces)), "DATA LEAKAGE between train and forever_test!"

    tr_sel = _sample_stratified(tr_pieces, args.max_train_pieces, args.seed)
    va_sel = _sample_stratified(va_pieces, args.max_val_pieces, args.seed + 1)
    print(
        f"Building Beam-OBB parallelogram dataset | train_pieces={len(tr_sel)}/{len(tr_pieces)} "
        f"| val_pieces={len(va_sel)}/{len(va_pieces)} | max_pages={args.max_pages} | workers={args.workers}",
        flush=True,
    )

    from omr.io import make_toolkit
    _warm = make_toolkit(120)
    del _warm

    jobs = (
        [(pid, str(xp), "train", args.max_pages, args.seed) for pid, xp in tr_sel]
        + [(pid, str(xp), "val", args.max_pages, args.seed + 1) for pid, xp in va_sel]
    )

    tot = {
        "train": {"pieces": 0, "tiles": 0, "neg_tiles": 0, "beam_full": 0, "beam_hook": 0},
        "val": {"pieces": 0, "tiles": 0, "neg_tiles": 0, "beam_full": 0, "beam_hook": 0},
    }
    tr_pids: set[str] = set()
    va_pids: set[str] = set()
    errs = Counter()
    best_overlay = None
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_one_piece, j): j[2] for j in jobs}
        for fut in as_completed(futs):
            split_n = futs[fut]
            pid, st_p, err = fut.result()
            done += 1
            if err:
                errs[err] += 1
            elif st_p and st_p["tiles"] > 0:
                if split_n == "train":
                    tr_pids.add(pid)
                else:
                    va_pids.add(pid)
                tot[split_n]["pieces"] += 1
                for k in ("tiles", "neg_tiles", "beam_full", "beam_hook"):
                    tot[split_n][k] += st_p[k]
                ov = st_p.get("best_overlay")
                if ov is not None and (best_overlay is None or ov[0] > best_overlay[0]):
                    best_overlay = ov
            if done % 50 == 0 or done == len(jobs):
                print(
                    f"  Progress {done}/{len(jobs)} | train_tiles={tot['train']['tiles']} val_tiles={tot['val']['tiles']} "
                    f"| full={tot['train']['beam_full']} hook={tot['train']['beam_hook']} | {time.time() - t0:.1f}s",
                    flush=True,
                )

    assert not (tr_pids & va_pids), f"Overlap in beam_obb outputs: {tr_pids & va_pids}"

    data_yaml = (
        f"path: {OUT_ROOT.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: beam_full\n"
        f"  1: beam_hook\n"
    )
    (OUT_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")

    if best_overlay is not None:
        _render_debug_overlay(best_overlay[1], best_overlay[2], OUT_ROOT / "debug_overlay.png")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "piece_overlap": len(tr_pids & va_pids),
        "train": tot["train"],
        "val": tot["val"],
        "errors": dict(errs),
        "debug_overlay": str(OUT_ROOT / "debug_overlay.png") if best_overlay else None,
        "debug_source": best_overlay[1] if best_overlay else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== BEAM-OBB DATASET DONE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
