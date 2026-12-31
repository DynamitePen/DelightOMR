"""build_v2_measures.py — DelightOMR v2 零人工标注小节级数据工厂。

特性:
- 严格沿用 dataset_v3 清洗后的 active train / forever_test 隔离集合 (零泄漏);
- 仅使用 XML->图像直接渲染的可靠语料 ('asap', 'os', 'dm')，显式剔除 krn/ckrn;
- 利用 Verovio svgAdditionalAttribute=['measure@n', 'staff@n'] 提取 100% 像素精确的小节×谱表裁剪框;
- 配合 omr.v2_tokenizer 生成 100% 可逆的 [BOS, CLEF:*, KEY:*, TS:*, <V1>..., EOS] token 序列;
- 输出:
  D:/omr_data/delightomr_v2/crops/{train|val}/*.png
  D:/omr_data/delightomr_v2/{train_measures.jsonl, val_measures.jsonl, vocab.json, stats.json}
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

from scripts.cycle_manager import CYCLES_DIR, DS_ROOT, _load_state  # noqa: E402

OUT_ROOT = Path(rstr(DATA_ROOT / "delightomr_v2"))
RELIABLE_PREFIXES = ("asap", "os", "dm")
_PATH_LINE_RE = re.compile(r"M\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*L\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
_TRANS_RE = re.compile(r"translate\(\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*\)")


def _collect_active_pieces(txt_paths: list[Path]) -> dict[str, Path]:
    pieces: dict[str, Path] = {}
    for tp in txt_paths:
        if not tp.is_file():
            continue
        for raw in tp.read_text(encoding="utf-8").splitlines():
            p = raw.strip()
            if not p:
                continue
            if "\\pieces\\" in p:
                parts = p.split("\\pieces\\")
                pid = parts[1].split("\\")[0]
                prefix = pid.split("_")[0]
                if prefix not in RELIABLE_PREFIXES:
                    continue
                if pid not in pieces:
                    pieces_dir = Path(parts[0]) / "pieces" / pid
                    xml_p = pieces_dir / "score.musicxml"
                    if xml_p.is_file():
                        pieces[pid] = xml_p
    return pieces


def _sample_stratified(pieces: dict[str, Path], max_n: int, seed: int) -> list[tuple[str, Path]]:
    items = sorted(pieces.items())
    if max_n <= 0 or len(items) <= max_n:
        return items
    rng = random.Random(seed)
    by_pref: dict[str, list[tuple[str, Path]]] = {}
    for pid, xp in items:
        by_pref.setdefault(pid.split("_")[0], []).append((pid, xp))
    for k in by_pref:
        rng.shuffle(by_pref[k])
    chosen: list[tuple[str, Path]] = []
    # Keep all dm (rare), up to half asap (rich piano), fill rest with os
    dm = by_pref.get("dm", [])
    chosen.extend(dm[:max_n])
    rem = max_n - len(chosen)
    if rem > 0:
        asap = by_pref.get("asap", [])
        take_asap = min(len(asap), max(1, int(rem * 0.45)))
        chosen.extend(asap[:take_asap])
        rem = max_n - len(chosen)
    if rem > 0:
        os_l = by_pref.get("os", [])
        chosen.extend(os_l[:rem])
    chosen.sort()
    return chosen


def _parse_svg_measure_staff_boxes(svg: str, img_h: int, img_w: int) -> list[tuple[int, int, float, float, float, float, float]]:
    """Return list of (measure_num, staff_idx_1based, x1, y1, x2, y2, d_staff) in pixel coords."""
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

    out: list[tuple[int, int, float, float, float, float, float]] = []
    for el in root.iter():
        if el.attrib.get("class") != "measure":
            continue
        m_n_str = el.attrib.get("data-n")
        if not m_n_str or not m_n_str.isdigit():
            continue
        m_num = int(m_n_str)
        for ch in el:
            if ch.attrib.get("class") != "staff":
                continue
            s_n_str = ch.attrib.get("data-n")
            if not s_n_str or not s_n_str.isdigit():
                continue
            s_idx = int(s_n_str)
            # Extract exact horizontal staff line paths
            xs: list[float] = []
            ys: list[float] = []
            for p_el in ch:
                if p_el.tag.split("}")[-1] != "path":
                    continue
                d_str = p_el.attrib.get("d", "")
                mm = _PATH_LINE_RE.fullmatch(d_str.strip())
                if not mm:
                    continue
                x1s, y1s, x2s, y2s = map(float, mm.groups())
                if abs(y2s - y1s) <= 2.0 and abs(x2s - x1s) >= 20.0:
                    xs.extend((x1s, x2s))
                    ys.append(0.5 * (y1s + y2s))
            if len(ys) < 5 or not xs:
                continue
            ys.sort()
            # Take the 5 longest / evenly spaced lines
            y_top_svg = ys[0]
            y_bot_svg = ys[-1]
            d_svg = (y_bot_svg - y_top_svg) / 4.0
            if d_svg <= 1.0:
                continue
            x1_px = (min(xs) + tx - vb_x) * sx
            x2_px = (max(xs) + tx - vb_x) * sx
            y1_px = (y_top_svg + ty - vb_y) * sy
            y2_px = (y_bot_svg + ty - vb_y) * sy
            d_px = d_svg * sy
            out.append((m_num, s_idx, x1_px, y1_px, x2_px, y2_px, d_px))
    return out


def _process_one_piece(args_t: tuple[str, str, str, int, int, int, int]) -> tuple[str, list[dict], str | None]:
    pid, xml_str, split_name, max_pages, target_h, max_w, max_tok_len = args_t
    try:
        from music21 import converter, clef as m21clef, key as m21key, meter as m21meter
        from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
        from omr.v2_tokenizer import clef_to_tok, encode_measure

        xml_p = Path(xml_str)
        sc = converter.parse(xml_p)
        n_parts = len(sc.parts)
        if n_parts < 1 or n_parts > 4:
            return pid, [], f"skip n_parts={n_parts}"

        # Pre-encode all measures by (staff_idx_1based, measure_num)
        enc_map: dict[tuple[int, int], tuple[str, int, str, list[str]]] = {}
        for pi, p in enumerate(sc.parts):
            s_idx = pi + 1
            cur_clef, cur_ks, cur_ts = ("CLEF:G" if pi == 0 else "CLEF:F"), 0, "4/4"
            for m in p.getElementsByClass("Measure"):
                cl = next(iter(m.getElementsByClass(m21clef.Clef)), None)
                if cl is not None:
                    cur_clef = clef_to_tok(cl)
                ks = next(iter(m.getElementsByClass(m21key.KeySignature)), None)
                if ks is not None:
                    cur_ks = int(ks.sharps)
                ts = next(iter(m.getElementsByClass(m21meter.TimeSignature)), None)
                if ts is not None:
                    cur_ts = ts.ratioString
                if m.number <= 0:
                    continue
                toks = encode_measure(m, cur_clef, cur_ks, cur_ts, max_voices=2)
                if 5 <= len(toks) <= max_tok_len:
                    enc_map[(s_idx, int(m.number))] = (cur_clef, cur_ks, cur_ts, toks)

        if not enc_map:
            return pid, [], "empty enc_map"

        tk = make_toolkit(120)
        tk.setOptions({"svgAdditionalAttribute": ["measure@n", "staff@n"]})
        if not tk.loadFile(str(ensure_ascii(xml_p))):
            return pid, [], "verovio load failed"

        n_pg = min(int(tk.getPageCount()), max_pages)
        crop_dir = OUT_ROOT / "crops" / split_name
        crop_dir.mkdir(parents=True, exist_ok=True)
        recs: list[dict] = []

        for pno in range(1, n_pg + 1):
            svg = tk.renderToSVG(pno)
            if not svg:
                continue
            gray = svg_str_to_gray(svg)
            if gray is None or gray.size == 0:
                continue
            H, W = gray.shape
            boxes = _parse_svg_measure_staff_boxes(svg, H, W)
            if not boxes:
                continue
            max_sn = max(b[1] for b in boxes)
            if max_sn != n_parts:
                # Avoid mismatched multi-staff-per-part scores (e.g. organ / collapsed staff)
                return pid, [], f"staff mismatch verovio={max_sn} m21={n_parts}"

            for m_num, s_idx, x1, y1, x2, y2, d_px in boxes:
                ent = enc_map.get((s_idx, m_num))
                if ent is None:
                    continue
                clef_tok, key_sharps, ts_str, toks = ent
                pad_x = 0.45 * d_px
                pad_y = 2.0 * d_px
                cx1 = max(0, int(round(x1 - pad_x)))
                cx2 = min(W, int(round(x2 + pad_x)))
                cy1 = max(0, int(round(y1 - pad_y)))
                cy2 = min(H, int(round(y2 + pad_y)))
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < 32 or ch < 24:
                    continue
                crop = gray[cy1:cy2, cx1:cx2]
                dark_ratio = float((crop < 200).mean())
                if not (0.005 <= dark_ratio <= 0.55):
                    continue
                # Resize to fixed height target_h preserving aspect ratio; cap width at max_w
                scale = target_h / float(ch)
                new_w = max(16, int(round(cw * scale)))
                if new_w > max_w:
                    # Skip extremely wide measures instead of squashing horizontally
                    continue
                resized = cv2.resize(crop, (new_w, target_h), interpolation=cv2.INTER_AREA)
                out_name = f"{pid}_p{pno}_s{s_idx}_m{m_num}.png"
                out_path = crop_dir / out_name
                cv2.imencode(".png", resized)[1].tofile(str(out_path))
                recs.append({
                    "piece_id": pid,
                    "split": split_name,
                    "page": pno,
                    "staff": s_idx,
                    "measure": m_num,
                    "img": str(out_path),
                    "w": new_w,
                    "h": target_h,
                    "clef": clef_tok,
                    "key": key_sharps,
                    "ts": ts_str,
                    "tokens": toks,
                })
        return pid, recs, None
    except Exception as e:
        return pid, [], str(e)[:120]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-pieces", type=int, default=500)
    ap.add_argument("--max-val-pieces", type=int, default=100)
    ap.add_argument("--max-pages", type=int, default=2)
    ap.add_argument("--target-h", type=int, default=128)
    ap.add_argument("--max-w", type=int, default=512)
    ap.add_argument("--max-tok-len", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    st = _load_state()
    tr_cdir = CYCLES_DIR / f"train_cycle_{st['train_cycle_idx']:02d}"
    tr_pieces = _collect_active_pieces(sorted(tr_cdir.glob("shard_*.txt")))
    va_pieces = _collect_active_pieces([CYCLES_DIR / "forever_test_all.txt"])

    # Strict zero-overlap assertion
    overlap = set(tr_pieces.keys()) & set(va_pieces.keys())
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"

    tr_sel = _sample_stratified(tr_pieces, args.max_train_pieces, args.seed)
    va_sel = _sample_stratified(va_pieces, args.max_val_pieces, args.seed + 1)
    print(
        f"Building DelightOMR v2 measure dataset | "
        f"train_pieces={len(tr_sel)}/{len(tr_pieces)} (reliable asap/os/dm) | "
        f"val_pieces={len(va_sel)}/{len(va_pieces)} | workers={args.workers}",
        flush=True,
    )

    # Warm Verovio font directory once before spawning workers (avoids WinError 183 copy race!)
    from omr.io import make_toolkit
    _warm_tk = make_toolkit(120)
    del _warm_tk

    jobs = [
        (pid, str(xp), "train", args.max_pages, args.target_h, args.max_w, args.max_tok_len)
        for pid, xp in tr_sel
    ] + [
        (pid, str(xp), "val", args.max_pages, args.target_h, args.max_w, args.max_tok_len)
        for pid, xp in va_sel
    ]

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    errors = Counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one_piece, j) for j in jobs]
        for fut in as_completed(futs):
            pid, recs, err = fut.result()
            done += 1
            if err:
                errors[err.split("=")[0]] += 1
            elif recs:
                if recs[0]["split"] == "train":
                    train_recs.extend(recs)
                else:
                    val_recs.extend(recs)
            if done % 50 == 0 or done == len(jobs):
                print(
                    f"  Progress {done}/{len(jobs)} | train_crops={len(train_recs)} val_crops={len(val_recs)} "
                    f"| skipped={sum(errors.values())} | {time.time() - t0:.1f}s",
                    flush=True,
                )

    train_pids = {r["piece_id"] for r in train_recs}
    val_pids = {r["piece_id"] for r in val_recs}
    assert not (train_pids & val_pids), f"Overlap in outputs: {train_pids & val_pids}"

    from omr.v2_tokenizer import Vocab
    vocab = Vocab.build_from_sequences([r["tokens"] for r in train_recs], min_freq=1)
    vocab.save(OUT_ROOT / "vocab.json")

    (OUT_ROOT / "train_measures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
        encoding="utf-8",
    )
    (OUT_ROOT / "val_measures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n",
        encoding="utf-8",
    )
    stats = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_pieces_used": len(train_pids),
        "val_pieces_used": len(val_pids),
        "train_measures": len(train_recs),
        "val_measures": len(val_recs),
        "vocab_size": len(vocab),
        "train_by_prefix": dict(Counter(r["piece_id"].split("_")[0] for r in train_recs)),
        "val_by_prefix": dict(Counter(r["piece_id"].split("_")[0] for r in val_recs)),
        "skip_reasons": dict(errors),
        "avg_tok_len": round(float(np.mean([len(r["tokens"]) for r in train_recs])), 2) if train_recs else 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V2 DATASET DONE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
