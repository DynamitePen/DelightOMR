"""build_v25_pro_dataset.py — 扩展多页钢琴大谱表训练集 (DelightOMR v2.5-Pro)。

核心策略:
- 严守 zero-leakage:
  1) 训练集仅取 cycle_manager 当前 train_cycle_XX 中可靠 XML 语料 ('asap', 'os', 'dm');
  2) 显式剔除所有 forever_test 曲目 ID 以及 training/evaluator_lock.json 锁定测试曲目关键词;
  3) 验证集直接复用 D:/omr_data/delightomr_v25_grand/val_grand.jsonl 与完全一致的 278 词表 vocab.json，
     确保 v2.5-Pro 可从 delightomr_v25_grand_best.pt 无损热启动并与 0.9349 正面可比！
- 深度挖掘被埋没的多页钢琴谱:
  - asap (浪漫派/古典派高密度钢琴曲): 默认导出前 16 页 (原仅 2 页!)
  - dm: 默认导出前 12 页
  - os: 默认导出前 4 页
- 输出:
  D:/omr_data/delightomr_v25_pro/{crops/train/*.png, train_grand.jsonl, val_grand.jsonl, vocab.json, stats.json}
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.v25_grand import encode_grand_tokens  # noqa: E402
from scripts.audit_lock import HARD_EXCLUDED_SUBSTRINGS, LOCK_PATH  # noqa: E402
from scripts.build_v2_measures import _collect_active_pieces, _parse_svg_measure_staff_boxes  # noqa: E402
from scripts.cycle_manager import CYCLES_DIR, _load_state  # noqa: E402

SRC_V25 = Path(rstr(DATA_ROOT / "delightomr_v25_grand"))
OUT_ROOT = Path(rstr(DATA_ROOT / "delightomr_v25_pro"))


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _load_locked_keys() -> set[str]:
    keys = set(HARD_EXCLUDED_SUBSTRINGS)
    if LOCK_PATH.is_file():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        for rel in list(lock.get("eval_sources", {})) + list(lock.get("eval_pool", {})):
            nk = _norm_key(Path(rel).stem)
            if len(nk) >= 6:
                keys.add(nk)
    return keys


def _process_piece_grand(args_t: tuple[str, str, int, int, int, int, int]) -> tuple[str, list[dict], str | None]:
    pid, xml_str, max_pages, target_h, max_w, max_tok_per_hand, max_joint_toks = args_t
    try:
        from music21 import clef as m21clef, converter, key as m21key, meter as m21meter
        from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
        from omr.v2_tokenizer import clef_to_tok, encode_measure

        xml_p = Path(xml_str)
        sc = converter.parse(xml_p)
        n_parts = len(sc.parts)
        if n_parts not in (2, 3):
            return pid, [], f"skip n_parts={n_parts}"

        # 2-part piano: (1, 2); 3-part song/accompaniment: (2, 3)
        rh_s, lh_s = (1, 2) if n_parts == 2 else (2, 3)

        enc_map: dict[tuple[int, int], tuple[str, int, str, list[str]]] = {}
        for pi in (rh_s - 1, lh_s - 1):
            s_idx = pi + 1
            p = sc.parts[pi]
            cur_clef, cur_ks, cur_ts = ("CLEF:G" if pi == rh_s - 1 else "CLEF:F"), 0, "4/4"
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
                if m.number is None or int(m.number) <= 0:
                    continue
                toks = encode_measure(m, cur_clef, cur_ks, cur_ts, max_voices=2)
                if 5 <= len(toks) <= max_tok_per_hand:
                    enc_map[(s_idx, int(m.number))] = (cur_clef, cur_ks, cur_ts, toks)

        if not enc_map:
            return pid, [], "empty enc_map"

        tk = make_toolkit(120)
        tk.setOptions({"svgAdditionalAttribute": ["measure@n", "staff@n"]})
        if not tk.loadFile(str(ensure_ascii(xml_p))):
            return pid, [], "verovio load failed"

        n_pg = min(int(tk.getPageCount()), max_pages)
        crop_dir = OUT_ROOT / "crops" / "train"
        crop_dir.mkdir(parents=True, exist_ok=True)
        pair_kind = "2st_12" if n_parts == 2 else "3st_23"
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
            if max(b[1] for b in boxes) != n_parts:
                return pid, [], "staff mismatch"

            by_m: dict[int, dict[int, tuple[float, float, float, float, float]]] = {}
            for m_num, s_idx, x1, y1, x2, y2, d_px in boxes:
                by_m.setdefault(m_num, {})[s_idx] = (x1, y1, x2, y2, d_px)

            for m_num, sb_map in sorted(by_m.items()):
                if rh_s not in sb_map or lh_s not in sb_map:
                    continue
                ent_r = enc_map.get((rh_s, m_num))
                ent_l = enc_map.get((lh_s, m_num))
                if ent_r is None or ent_l is None:
                    continue
                cl_r, ks_r, ts_r, toks_r = ent_r
                cl_l, ks_l, ts_l, toks_l = ent_l
                if ts_r != ts_l or ks_r != ks_l:
                    continue
                joint_toks = encode_grand_tokens(toks_r, toks_l)
                if len(joint_toks) > max_joint_toks:
                    continue

                rx1, ry1, rx2, ry2, dr = sb_map[rh_s]
                lx1, ly1, lx2, ly2, dl = sb_map[lh_s]
                pad_x = 0.45 * max(dr, dl)
                cx1 = max(0, int(round(min(rx1, lx1) - pad_x)))
                cx2 = min(W, int(round(max(rx2, lx2) + pad_x)))
                ry1_p, ry2_p = max(0, int(round(ry1 - 2.0 * dr))), min(H, int(round(ry2 + 2.0 * dr)))
                ly1_p, ly2_p = max(0, int(round(ly1 - 2.0 * dl))), min(H, int(round(ly2 + 2.0 * dl)))
                cw = cx2 - cx1
                hr, hl = ry2_p - ry1_p, ly2_p - ly1_p
                if cw < 32 or hr < 24 or hl < 24:
                    continue
                wr = max(16, int(round(cw * (target_h / float(hr)))))
                wl = max(16, int(round(cw * (target_h / float(hl)))))
                w_shared = max(wr, wl)
                if w_shared > max_w:
                    continue

                p_rh = crop_dir / f"{pid}_p{pno}_rh_m{m_num}.png"
                p_lh = crop_dir / f"{pid}_p{pno}_lh_m{m_num}.png"
                if not (p_rh.is_file() and p_lh.is_file()):
                    im_r = gray[ry1_p:ry2_p, cx1:cx2]
                    im_l = gray[ly1_p:ly2_p, cx1:cx2]
                    dr_ink = float((im_r < 200).mean())
                    dl_ink = float((im_l < 200).mean())
                    if not (0.005 <= dr_ink <= 0.55 and 0.005 <= dl_ink <= 0.55):
                        continue
                    im_r_rs = cv2.resize(im_r, (w_shared, target_h), interpolation=cv2.INTER_AREA)
                    im_l_rs = cv2.resize(im_l, (w_shared, target_h), interpolation=cv2.INTER_AREA)
                    cv2.imencode(".png", im_r_rs)[1].tofile(str(p_rh))
                    cv2.imencode(".png", im_l_rs)[1].tofile(str(p_lh))

                recs.append({
                    "piece_id": pid,
                    "split": "train",
                    "page": pno,
                    "measure": m_num,
                    "kind": pair_kind,
                    "img_rh": str(p_rh),
                    "img_lh": str(p_lh),
                    "w": w_shared,
                    "clef_rh": cl_r,
                    "clef_lh": cl_l,
                    "key": int(ks_r),
                    "ts": ts_r,
                    "tokens": joint_toks,
                })
        return pid, recs, None
    except Exception as e:
        return pid, [], str(e)[:120]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap-max-pages", type=int, default=16)
    ap.add_argument("--dm-max-pages", type=int, default=12)
    ap.add_argument("--os-max-pages", type=int, default=4)
    ap.add_argument("--target-h", type=int, default=128)
    ap.add_argument("--max-w", type=int, default=640)
    ap.add_argument("--max-tok-per-hand", type=int, default=192)
    ap.add_argument("--max-joint-toks", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_V25 / "vocab.json", OUT_ROOT / "vocab.json")
    shutil.copy2(SRC_V25 / "val_grand.jsonl", OUT_ROOT / "val_grand.jsonl")

    val_pids = {json.loads(ln)["piece_id"] for ln in (OUT_ROOT / "val_grand.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    locked_keys = _load_locked_keys()

    st = _load_state()
    tr_cdir = CYCLES_DIR / f"train_cycle_{st['train_cycle_idx']:02d}"
    tr_pieces = _collect_active_pieces(sorted(tr_cdir.glob("shard_*.txt")))
    va_pieces = _collect_active_pieces([CYCLES_DIR / "forever_test_all.txt"])

    # Strict zero-leakage filtering
    clean_train: list[tuple[str, Path, int]] = []
    excluded_leaks = 0
    for pid, xp in sorted(tr_pieces.items()):
        if pid in val_pids or pid in va_pieces:
            excluded_leaks += 1
            continue
        nk = _norm_key(pid)
        if any(lk in nk for lk in locked_keys):
            excluded_leaks += 1
            continue
        pref = pid.split("_")[0]
        if pref == "asap":
            mp = args.asap_max_pages
        elif pref == "dm":
            mp = args.dm_max_pages
        else:
            mp = args.os_max_pages
        clean_train.append((pid, xp, mp))

    print(
        f"Building DelightOMR v2.5-Pro multi-page dataset | pieces={len(clean_train)} "
        f"(excluded={excluded_leaks}) | asap_pg={args.asap_max_pages} dm_pg={args.dm_max_pages} os_pg={args.os_max_pages} "
        f"| workers={args.workers}",
        flush=True,
    )

    from omr.io import make_toolkit
    _wtk = make_toolkit(120)
    del _wtk

    jobs = [
        (pid, str(xp), mp, args.target_h, args.max_w, args.max_tok_per_hand, args.max_joint_toks)
        for pid, xp, mp in clean_train
    ]

    train_recs: list[dict] = []
    errors = Counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_piece_grand, j) for j in jobs]
        for fut in as_completed(futs):
            _pid, recs, err = fut.result()
            done += 1
            if err:
                errors[err.split("=")[0]] += 1
            elif recs:
                train_recs.extend(recs)
            if done % 100 == 0 or done == len(jobs):
                print(
                    f"  Progress {done}/{len(jobs)} | train_pairs={len(train_recs)} "
                    f"| skipped={sum(errors.values())} | {time.time() - t0:.1f}s",
                    flush=True,
                )

    tr_pids_out = {r["piece_id"] for r in train_recs}
    overlap = tr_pids_out & val_pids
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"

    (OUT_ROOT / "train_grand.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
        encoding="utf-8",
    )
    stats = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_pairs": len(train_recs),
        "val_pairs_locked": sum(1 for ln in (OUT_ROOT / "val_grand.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()),
        "train_pieces": len(tr_pids_out),
        "val_pieces": len(val_pids),
        "piece_overlap": len(overlap),
        "excluded_leaks": excluded_leaks,
        "train_by_prefix": dict(Counter(r["piece_id"].split("_")[0] for r in train_recs)),
        "train_by_kind": dict(Counter(r["kind"] for r in train_recs)),
        "skip_reasons": dict(errors),
        "pages_cfg": {"asap": args.asap_max_pages, "dm": args.dm_max_pages, "os": args.os_max_pages},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V2.5-PRO DATASET DONE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
