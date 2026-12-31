"""build_system_tiles_159.py — 从 domain_full_159 切出高清重叠单系统条带(Stage-2 训练数据)。

无须重新渲染 Verovio! 直接读取已验收的 domain_full_159 (images/labels/train.txt/val.txt),
严格保持相同的乐曲级 train/val 划分(零泄漏)。

用法:
    python scripts/build_system_tiles_159.py --src D:/omr_data/domain_full_159 --out D:/omr_data/domain_tiles_159
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from omr.io import imread_gray  # noqa: E402
from omr.svg_truth import load_classes159  # noqa: E402

SPANNING_CLASSES = {
    "staff", "beam", "slur", "tie",
    "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
    "tupletBracket", "ottavaBracket",
}

RARE_KEEP_CLASSES = {
    "dynamicS", "dynamicZ", "dynamicR",
    "tupletBracket", "tuplet2", "tuplet3", "tuplet4", "tuplet5",
    "tuplet6", "tuplet7", "tuplet8", "tuplet9",
    "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
    "keyboardPedalPed", "keyboardPedalUp",
    "flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown",
    "flag32ndUp", "flag32ndDown",
}


def _mild_scan_degrade(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    """坐标不变的光度轻微扫描退化(无几何畸变，标签 100% 像素级精确)。"""
    img = gray.astype(np.float32)
    alpha = rng.uniform(0.82, 1.15)
    beta = rng.uniform(-18.0, 12.0)
    img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.70:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(0.4, 0.9))
    if rng.random() < 0.75:
        np_rng = np.random.default_rng(rng.randint(0, 10**9))
        noise = np_rng.normal(0.0, rng.uniform(3.0, 8.0), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    q = rng.randint(68, 90)
    ok_j, jbuf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok_j:
        dec = cv2.imdecode(jbuf, cv2.IMREAD_GRAYSCALE)
        if dec is not None:
            return dec
    return img


def group_staves_into_systems(staff_boxes: list[tuple[float, float, float, float]]):
    """按竖直间距把 staff 框聚合成系统 [(x1, y1, x2, y2, staff_h)]。"""
    if not staff_boxes:
        return []
    hs = sorted(max(1.0, b[3] - b[1]) for b in staff_boxes)
    med_h = hs[len(hs) // 2]
    sb = sorted(staff_boxes, key=lambda b: b[1])
    groups = [[sb[0]]]
    for b in sb[1:]:
        prev_y2 = max(x[3] for x in groups[-1])
        if b[1] - prev_y2 <= 2.2 * med_h:
            groups[-1].append(b)
        else:
            groups.append([b])
    out = []
    for grp in groups:
        out.append((
            min(b[0] for b in grp),
            min(b[1] for b in grp),
            max(b[2] for b in grp),
            max(b[3] for b in grp),
            med_h,
        ))
    return out


def compute_system_tiles(H: int, W: int, staff_boxes: list[tuple[float, float, float, float]]):
    """返回 [(tx1, ty1, tx2, ty2, sys_idx, tile_idx)]。"""
    systems = group_staves_into_systems(staff_boxes)
    if not systems:
        return []
    tiles = []
    for si, (_sx1, sy1, _sx2, sy2, med_h) in enumerate(systems):
        ty1 = max(0, int(round(sy1 - 2.0 * med_h)))
        ty2 = min(H, int(round(sy2 + 2.2 * med_h)))
        if ty2 - ty1 < 40:
            continue
        if W > 2800:
            x_ranges = [
                (0, int(round(W * 0.40))),
                (int(round(W * 0.30)), int(round(W * 0.70))),
                (int(round(W * 0.60)), W),
            ]
        else:
            x_ranges = [
                (0, min(W, int(round(W * 0.58)))),
                (max(0, int(round(W * 0.42))), W),
            ]
        for ti, (tx1, tx2) in enumerate(x_ranges):
            if tx2 - tx1 >= 100:
                tiles.append((tx1, ty1, tx2, ty2, si, ti))
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=rstr(DATA_ROOT / "domain_full_159"))
    ap.add_argument("--out", default=rstr(DATA_ROOT / "domain_tiles_159"))
    ap.add_argument("--dataset-name", default="domain_tiles_159")
    ap.add_argument("--scan-aug-frac", type=float, default=0.0)
    ap.add_argument("--max-tiles", type=int, default=11500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    src = Path(args.src)
    out = Path(args.out)
    img_out = out / "images"
    lbl_out = out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    classes = load_classes159(src / "classes.txt")
    cid_map = {c: i for i, c in enumerate(classes)}
    staff_cid = cid_map["staff"]
    spanning_cids = {cid_map[c] for c in SPANNING_CLASSES if c in cid_map}
    rare_cids = {cid_map[c] for c in RARE_KEEP_CLASSES if c in cid_map}

    train_src = [Path(l.strip()) for l in (src / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_src = [Path(l.strip()) for l in (src / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    splits = [("train", p) for p in train_src] + [("val", p) for p in val_src]
    print(f"扫描 {len(splits)} 页 (train={len(train_src)}, val={len(val_src)}) ...", flush=True)

    # 第一遍: 收集所有候选切片元数据(不写图),方便精确抽样保留全部稀有类切片
    rare_cands = []
    common_cands = []

    for split_name, img_path in splits:
        lbl_path = src / "labels" / f"{img_path.stem}.txt"
        if not img_path.is_file() or not lbl_path.is_file():
            continue
        raw_lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not raw_lines:
            continue
        # 快速读图像尺寸(用 PNG IHDR,无需解码像素!)
        hdr = img_path.read_bytes()[:24]
        if hdr[:8] != b"\x89PNG\r\n\x1a\n":
            continue
        W = int.from_bytes(hdr[16:20], "big")
        H = int.from_bytes(hdr[20:24], "big")

        boxes = []
        staff_boxes = []
        for l in raw_lines:
            cs, cxs, cys, ws, hs = l.split()
            cid = int(cs)
            cx, cy, bw, bh = float(cxs) * W, float(cys) * H, float(ws) * W, float(hs) * H
            x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
            boxes.append((cid, x1, y1, x2, y2))
            if cid == staff_cid:
                staff_boxes.append((x1, y1, x2, y2))

        for tx1, ty1, tx2, ty2, si, ti in compute_system_tiles(H, W, staff_boxes):
            tw, th = tx2 - tx1, ty2 - ty1
            kept = []
            is_rare = False
            for cid, x1, y1, x2, y2 in boxes:
                ix1, iy1 = max(tx1, x1), max(ty1, y1)
                ix2, iy2 = min(tx2, x2), min(ty2, y2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                ow, oh = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
                iw, ih = ix2 - ix1, iy2 - iy1
                orig_area = ow * oh
                inter_area = iw * ih
                if cid in spanning_cids:
                    if inter_area / orig_area < 0.40 and iw / ow < 0.40:
                        continue
                    if iw < 6.0 or ih < 3.0:
                        continue
                else:
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    if not (tx1 <= cx <= tx2 and ty1 <= cy <= ty2):
                        continue
                    if inter_area / orig_area < 0.65:
                        continue
                ncx = (0.5 * (ix1 + ix2) - tx1) / tw
                ncy = (0.5 * (iy1 + iy2) - ty1) / th
                nw = iw / tw
                nh = ih / th
                kept.append((cid, ncx, ncy, nw, nh))
                if cid in rare_cids:
                    is_rare = True
            if len(kept) < 5:
                continue
            item = (split_name, img_path, (tx1, ty1, tx2, ty2, si, ti), kept)
            if is_rare:
                rare_cands.append(item)
            else:
                common_cands.append(item)

    print(f"候选切片: rare={len(rare_cands)}, common={len(common_cands)}, total={len(rare_cands)+len(common_cands)}", flush=True)
    # 抽样控制上限(优先全留 rare,若 rare 本身超上限则随机保留 args.max_tiles)
    if len(rare_cands) >= args.max_tiles:
        rng.shuffle(rare_cands)
        selected = rare_cands[: args.max_tiles]
    else:
        need = args.max_tiles - len(rare_cands)
        rng.shuffle(common_cands)
        selected = rare_cands + common_cands[:need]
    print(f"最终保留切片: {len(selected)}", flush=True)

    # 按源图分组一次性解码写入(IO 极快!)
    by_img: dict[Path, list] = {}
    for item in selected:
        by_img.setdefault(item[1], []).append(item)

    train_out, val_out = [], []
    cls_counts = Counter()
    dbg_saved = 0
    dbg_dir = Path(rstr(DATA_ROOT / "debug_svg_truth"))
    dbg_dir.mkdir(parents=True, exist_ok=True)

    for idx, (img_path, items) in enumerate(by_img.items(), 1):
        gray = imread_gray(img_path)
        if gray is None:
            continue
        for split_name, _p, (tx1, ty1, tx2, ty2, si, ti), kept in items:
            crop = gray[ty1:ty2, tx1:tx2]
            stem = f"{img_path.stem}_s{si}_t{ti}"
            out_png = img_out / f"{stem}.png"
            ok_enc, buf = cv2.imencode(".png", crop)
            if not ok_enc:
                continue
            out_png.write_bytes(buf.tobytes())
            lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in kept]
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            for cid, *_ in kept:
                cls_counts[classes[cid]] += 1
            (val_out if split_name == "val" else train_out).append(str(out_png.resolve()))

            # 仅对训练集生成坐标不变的轻微扫描退化副本(增强扫描件/拍照鲁棒性)
            if split_name == "train" and args.scan_aug_frac > 0.0 and rng.random() < args.scan_aug_frac:
                deg = _mild_scan_degrade(crop, rng)
                stem_s = f"{stem}_scan"
                out_scan = img_out / f"{stem_s}.png"
                ok_s, buf_s = cv2.imencode(".png", deg)
                if ok_s:
                    out_scan.write_bytes(buf_s.tobytes())
                    (lbl_out / f"{stem_s}.txt").write_text("\n".join(lines), encoding="utf-8")
                    train_out.append(str(out_scan.resolve()))

            # 保存 2 张可视化调试切片(优先选含稀有力度或附点的切片)
            if dbg_saved < 2 and any(classes[k[0]] in ("dynamicS", "dynamicZ", "dynamicP", "augmentationDot") for k in kept):
                vis = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
                th, tw = crop.shape
                for cid, cx, cy, w, h in kept:
                    cn = classes[cid]
                    x1 = int((cx - w / 2) * tw)
                    y1 = int((cy - h / 2) * th)
                    x2 = int((cx + w / 2) * tw)
                    y2 = int((cy + h / 2) * th)
                    if cn.startswith("dynamic") and "Hairpin" not in cn:
                        col = (0, 0, 255)
                    elif cn == "augmentationDot" or cn.startswith("tuplet"):
                        col = (255, 0, 255)
                    elif "Hairpin" in cn:
                        col = (255, 0, 0)
                    else:
                        col = (0, 170, 0)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1)
                ok2, buf2 = cv2.imencode(".png", vis)
                if ok2:
                    (dbg_dir / f"tile_check_{dbg_saved}.png").write_bytes(buf2.tobytes())
                    dbg_saved += 1

        if idx % 500 == 0 or idx == len(by_img):
            print(f"  [{idx}/{len(by_img)}] pages sliced | train={len(train_out)} val={len(val_out)}", flush=True)

    rng.shuffle(train_out)
    (out / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
    (out / "train.txt").write_text("\n".join(train_out), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val_out), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )

    stats = {
        "total_tiles": len(train_out) + len(val_out),
        "train_tiles": len(train_out),
        "val_tiles": len(val_out),
        "active_classes": len(cls_counts),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "key_counts": {
            k: cls_counts[k] for k in [
                "dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR",
                "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
                "augmentationDot", "tupletBracket", "tuplet3",
                "clefG", "clefF", "clefC",
                "accidentalSharp", "accidentalFlat", "accidentalNatural",
                "noteheadBlackOnLine", "noteheadBlackInSpace",
                "noteheadHalfOnLine", "noteheadHalfInSpace",
                "restQuarter", "rest8th", "restHalf", "restWhole",
                "flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown", "flag32ndUp", "flag32ndDown",
                "slur", "tie", "stem", "beam", "barline", "brace", "staff",
            ]
        },
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    from training.registry import register_dataset
    register_dataset(
        args.dataset_name,
        str(out),
        {
            "source": f"{src.name} high-res overlapping system strips (2x-3x tiles, scan_aug={args.scan_aug_frac})",
            "n_classes": 159,
            "n_train": len(train_out),
            "n_val": len(val_out),
            "active_classes": len(cls_counts),
            "note": "Exact piece-grouped split preserved; rare s/z/r/tuplet/hairpin/pedal/flag tiles kept; train shuffled",
        },
    )

    print(f"\n=== 完成 {args.dataset_name} ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
