"""build_v3_multifont_dataset.py — 构建 DelightOMR v3-NeXt2D 8 字体防泄漏大谱表数据集。

组成部分:
1. 复用 D:/omr_data/delightomr_v25_mega 的全部 89,892 条 Leipzig 训练对与 16,746 条锁定验证对，
   无损转换为纵向时间对齐 (Beat-Interleaved) v3 Token 序列:
   [<BOS>, CLEF_R, CLEF_L, KEY:k, TS:n/d, <SLICE>, (<R1>..)(<R2>..)(<L1>..)(<L2>..), ..., <EOS>]
2. 从 D:/omr_data/clean/{chopin, kernscores, lieder} 中抽取 ~220 首防泄漏 2/3 谱表曲目
   (严格 4 层防泄漏 + SHA-1 音乐指纹去重 + bad_verovio_pids 跳过 + 子进程隔离容错)，
   在 7 款非 Leipzig SMuFL 字体上随机化 Verovio 排版参数 (`stemWidth`, `spacingLinear`, `spacingStaff`) 渲染：
   Leland 24% / Bravura 18% / FinaleMaestro 16% / Gootville 14% / Sebastian 12% / Petaluma 10% / MuseJazz 6%
3. 从已在 val_grand.jsonl 中的 forever_test 曲目挑选 ~24 首 (绝对不进训练集!) 在 7 款非 Leipzig 字体上渲染
   锁定跨字体盲测验证集 `val_v3_multifont.jsonl`。
4. 严格断言 piece_overlap == 0 与 fp_test_overlap == 0，输出 `vocab.json` (283) 与 `stats.json`。
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.v3_next2d import build_v3_vocab, v25_tokens_to_v3_interleaved  # noqa: E402
from scripts.audit_lock import HARD_EXCLUDED_SUBSTRINGS, LOCK_PATH  # noqa: E402
from scripts.build_v2_measures import _parse_svg_measure_staff_boxes  # noqa: E402
from scripts.build_v25_mega_dataset import (  # noqa: E402
    CLEAN_ROOT,
    EXPLICIT_OPUS_BLOCKLIST,
    MANIFEST_MASTER,
    _fast_part_count,
    _krn_fingerprint,
    _musicxml_fingerprint,
    _norm_key,
    _safe_pid,
)

SRC_MEGA = Path(rstr(DATA_ROOT / "delightomr_v25_mega"))
SRC_PRO = Path(rstr(DATA_ROOT / "delightomr_v25_pro"))
OUT_ROOT = Path(rstr(DATA_ROOT / "delightomr_v3_next2d"))

NON_LEIPZIG_FONT_WEIGHTS: list[tuple[str, float]] = [
    ("Leland", 0.24),
    ("Bravura", 0.18),
    ("FinaleMaestro", 0.16),
    ("Gootville", 0.14),
    ("Sebastian", 0.12),
    ("Petaluma", 0.10),
    ("MuseJazz", 0.06),
]


def _pick_font_deterministic(key: str) -> str:
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    acc = 0.0
    for font_name, w in NON_LEIPZIG_FONT_WEIGHTS:
        acc += w
        if h <= acc:
            return font_name
    return NON_LEIPZIG_FONT_WEIGHTS[-1][0]


def _process_piece_multifont(args_t: tuple) -> tuple[str, list[dict], str | None]:
    pid, xml_str, split_name, font_name, max_pages, target_h, max_w, max_tok_per_hand, max_v3_toks, seed = args_t
    try:
        from music21 import clef as m21clef, converter, key as m21key, meter as m21meter
        from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
        from omr.v2_tokenizer import clef_to_tok, encode_measure
        from omr.v25_grand import encode_grand_tokens

        rng = random.Random(int(seed))
        xml_p = Path(xml_str)
        sc = converter.parse(str(xml_p))
        n_parts = len(sc.parts)
        if n_parts not in (2, 3):
            return pid, [], f"skip n_parts={n_parts}"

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

        tk = make_toolkit(120, font=font_name)
        stem_w = round(rng.uniform(0.16, 0.28), 3)
        spacing_lin = round(rng.uniform(0.20, 0.32), 3)
        spacing_st = int(rng.randint(10, 15))
        tk.setOptions({
            "svgAdditionalAttribute": ["measure@n", "staff@n"],
            "stemWidth": stem_w,
            "spacingLinear": spacing_lin,
            "spacingStaff": spacing_st,
        })
        if not tk.loadFile(str(ensure_ascii(xml_p))):
            return pid, [], "verovio load failed"

        n_pg = min(int(tk.getPageCount()), max_pages)
        sub_dir = "train_multifont" if split_name == "train" else "val_multifont"
        crop_dir = OUT_ROOT / "crops" / sub_dir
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
                v25_toks = encode_grand_tokens(toks_r, toks_l)
                v3_toks = v25_tokens_to_v3_interleaved(v25_toks)
                if len(v3_toks) > max_v3_toks:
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

                fn_tag = f"{pid}_{font_name}_p{pno}_m{m_num}"
                p_rh = crop_dir / f"{fn_tag}_rh.png"
                p_lh = crop_dir / f"{fn_tag}_lh.png"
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
                    "split": split_name,
                    "font": font_name,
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
                    "tokens": v3_toks,
                })
        return pid, recs, None
    except Exception as e:
        return pid, [], str(e)[:120]


def _run_jobs_chunked(
    jobs: list[tuple],
    workers: int,
    bad_pids_path: Path,
    label: str,
    t0: float,
    chunk_sz: int = 40,
) -> tuple[list[dict], Counter]:
    bad_pids: set[str] = set()
    if bad_pids_path.is_file():
        bad_pids = {ln.strip() for ln in bad_pids_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def _run_isolated(job_t: tuple) -> tuple[str, list[dict], str | None]:
        pid_i = job_t[0]
        if pid_i in bad_pids:
            return pid_i, [], "known_verovio_crash"
        tmp_out = OUT_ROOT / "_single_tmp.json"
        if tmp_out.is_file():
            try:
                tmp_out.unlink()
            except Exception:
                pass
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single-piece-json", json.dumps(list(job_t))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=75,
            )
            if proc.returncode != 0 or not tmp_out.is_file():
                bad_pids.add(pid_i)
                with bad_pids_path.open("a", encoding="utf-8") as bf:
                    bf.write(f"{pid_i}\n")
                return pid_i, [], f"verovio_segfault_rc_{proc.returncode}"
            payload = json.loads(tmp_out.read_text(encoding="utf-8"))
            return payload["pid"], payload["recs"], payload["err"]
        except subprocess.TimeoutExpired:
            bad_pids.add(pid_i)
            with bad_pids_path.open("a", encoding="utf-8") as bf:
                bf.write(f"{pid_i}\n")
            return pid_i, [], "verovio_timeout"
        except Exception as exc:
            return pid_i, [], str(exc)[:80]

    all_recs: list[dict] = []
    errors = Counter()
    done = 0
    for c_start in range(0, len(jobs), chunk_sz):
        raw_chunk = jobs[c_start : c_start + chunk_sz]
        chunk = [j for j in raw_chunk if j[0] not in bad_pids]
        skipped_known = len(raw_chunk) - len(chunk)
        if skipped_known:
            done += skipped_known
            errors["known_verovio_crash"] += skipped_known
        if not chunk:
            continue
        chunk_done_pids: set[str] = set()
        chunk_recs: list[dict] = []
        chunk_errs = Counter()
        pool_broken = False
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(_process_piece_multifont, j): j[0] for j in chunk}
                for fut in as_completed(fut_map):
                    pid_r, recs, err = fut.result()
                    chunk_done_pids.add(pid_r)
                    if err:
                        chunk_errs[err.split("=")[0]] += 1
                    elif recs:
                        chunk_recs.extend(recs)
        except BrokenProcessPool:
            pool_broken = True
            print(
                f"  [{label} CRASH-PROOF] BrokenProcessPool {c_start}..{c_start+len(raw_chunk)} "
                f"(saved {len(chunk_done_pids)}/{len(chunk)}); isolating remaining...",
                flush=True,
            )
        if pool_broken:
            for j in chunk:
                if j[0] in chunk_done_pids:
                    continue
                pid_r, recs, err = _run_isolated(j)
                chunk_done_pids.add(pid_r)
                if err:
                    print(f"    [ISOLATED SKIP] {pid_r}: {err}", flush=True)
                    chunk_errs[err.split("=")[0]] += 1
                elif recs:
                    chunk_recs.extend(recs)
        all_recs.extend(chunk_recs)
        errors.update(chunk_errs)
        done += len(chunk_done_pids)
        print(
            f"  [{label}] {done}/{len(jobs)} pieces | pairs={len(all_recs)} | skipped={sum(errors.values())} | {time.time() - t0:.1f}s",
            flush=True,
        )
    return all_recs, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-pieces", type=int, default=220)
    ap.add_argument("--val-pieces", type=int, default=24)
    ap.add_argument("--train-max-pages", type=int, default=10)
    ap.add_argument("--val-max-pages", type=int, default=3)
    ap.add_argument("--target-h", type=int, default=128)
    ap.add_argument("--max-w", type=int, default=768)
    ap.add_argument("--max-tok-per-hand", type=int, default=224)
    ap.add_argument("--max-v3-toks", type=int, default=320)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--single-piece-json", type=str, default="")
    args = ap.parse_args()

    if args.single_piece_json:
        j = tuple(json.loads(args.single_piece_json))
        pid_s, recs_s, err_s = _process_piece_multifont(j)
        out_f = OUT_ROOT / "_single_tmp.json"
        out_f.write_text(json.dumps({"pid": pid_s, "recs": recs_s, "err": err_s}, ensure_ascii=False), encoding="utf-8")
        return

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Pre-warm ASCII SMuFL font cache and Verovio resource dir once before spawning workers
    from omr.io import _ascii_smufl_font_pair, list_available_music_fonts, make_toolkit
    avail_fonts = set(list_available_music_fonts())
    for fn, _w in NON_LEIPZIG_FONT_WEIGHTS:
        assert fn in avail_fonts, f"Missing required SMuFL font: {fn} (available={sorted(avail_fonts)})"
        if fn != "Bravura":
            p_otf = _ascii_smufl_font_pair(fn)
            assert p_otf is not None and p_otf.is_file(), f"Failed to cache ASCII font pair for {fn}"
    _wtk = make_toolkit(120)
    del _wtk

    # 1. Build v3 vocab (278 -> 283)
    vocab = build_v3_vocab(SRC_MEGA / "vocab.json")
    vocab.save(OUT_ROOT / "vocab.json")
    print(f"Saved v3 vocab: {len(vocab)} tokens -> {OUT_ROOT / 'vocab.json'}", flush=True)

    # 2. Reuse all Leipzig train/val pairs from v2.5-Mega, converted to v3 beat-interleaved tokens
    print("Converting existing Leipzig v2.5-Mega train/val pairs to v3 beat-interleaved...", flush=True)
    leipzig_train_recs: list[dict] = []
    leipzig_val_recs: list[dict] = []
    dropped_train_len = 0
    for ln in (SRC_MEGA / "train_grand.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        t3 = v25_tokens_to_v3_interleaved(r["tokens"])
        if len(t3) > args.max_v3_toks:
            dropped_train_len += 1
            continue
        r["font"] = "Leipzig"
        r["tokens"] = t3
        leipzig_train_recs.append(r)

    val_pids: set[str] = set()
    for ln in (SRC_MEGA / "val_grand.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        val_pids.add(r["piece_id"])
        r["font"] = "Leipzig"
        r["tokens"] = v25_tokens_to_v3_interleaved(r["tokens"])
        leipzig_val_recs.append(r)

    print(
        f"  Leipzig reused: train={len(leipzig_train_recs)} (dropped>{args.max_v3_toks}: {dropped_train_len}) "
        f"| val={len(leipzig_val_recs)} ({len(val_pids)} pieces) | {time.time() - t0:.1f}s",
        flush=True,
    )

    # Save bad_verovio_pids seed from v2.5-Mega
    bad_pids_path = OUT_ROOT / "bad_verovio_pids.txt"
    if not bad_pids_path.is_file() and (SRC_MEGA / "bad_verovio_pids.txt").is_file():
        bad_pids_path.write_text((SRC_MEGA / "bad_verovio_pids.txt").read_text(encoding="utf-8"), encoding="utf-8")

    # 3. Build 4-layer anti-leakage filters & collect forever_test XMLs already in val_pids
    ft_pids: set[str] = set(val_pids)
    ft_stems: set[str] = set()
    ft_workgroups: set[str] = set()
    ft_xmls: list[Path] = []
    ft_val_candidates: list[tuple[str, Path]] = []
    base_train_pids = {r["piece_id"] for r in leipzig_train_recs}
    if MANIFEST_MASTER.is_file():
        for ln in MANIFEST_MASTER.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sp = str(r.get("split", ""))
            xp = Path(r.get("musicxml", "")) if r.get("musicxml") else None
            if sp == "forever_test":
                pid_ft = str(r.get("piece_id", ""))
                if pid_ft:
                    ft_pids.add(pid_ft)
                if r.get("src_path"):
                    ns = _norm_key(Path(r["src_path"]).stem)
                    if len(ns) >= 5:
                        ft_stems.add(ns)
                if r.get("work_group"):
                    wg = _norm_key(str(r["work_group"]))
                    if len(wg) >= 5:
                        ft_workgroups.add(wg)
                if xp and xp.is_file():
                    ft_xmls.append(xp)
                    if pid_ft in val_pids and _fast_part_count(xp) in (2, 3):
                        ft_val_candidates.append((pid_ft, xp))

    locked_norm_stems: set[str] = {_norm_key(x) for x in HARD_EXCLUDED_SUBSTRINGS}
    if LOCK_PATH.is_file():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        for rel in list(lock.get("eval_sources", {})) + list(lock.get("eval_pool", {})):
            nk = _norm_key(Path(rel).stem)
            if len(nk) >= 5:
                locked_norm_stems.add(nk)

    print("Computing anti-leakage SHA-1 fingerprints...", flush=True)
    test_fps: set[str] = set()
    for xp in ft_xmls:
        fp = _musicxml_fingerprint(xp)
        if fp:
            test_fps.add(fp)
    for d_name in ("eval_pool", "eval_sources"):
        d_p = ROOT / "data" / d_name
        if not d_p.is_dir():
            continue
        for f in sorted(d_p.iterdir()):
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            fp = _musicxml_fingerprint(f) if ext in (".xml", ".musicxml") else (_krn_fingerprint(f) if ext == ".krn" else None)
            if fp:
                test_fps.add(fp)
    print(f"  test_fps={len(test_fps)} | val_ft_candidates={len(ft_val_candidates)}", flush=True)

    # 4. Select ~220 leak-free 2/3-staff pieces from clean/{chopin, kernscores, lieder} for multi-font rendering
    # Note: deliberately re-rendering clean pieces in non-Leipzig fonts (distinct font images, zero test leakage).
    # We still deduplicate pieces *within* this multi-font pool by SHA-1 fingerprint!
    rng = random.Random(args.seed)
    known_bad = set()
    if bad_pids_path.is_file():
        known_bad = {ln.strip() for ln in bad_pids_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    sub_quotas = [
        ("chopin", "cln_chopin", max(1, int(args.target_pieces * 0.30))),
        ("kernscores", "cln_kern", max(1, int(args.target_pieces * 0.45))),
        ("lieder", "cln_lieder", max(1, args.target_pieces - int(args.target_pieces * 0.30) - int(args.target_pieces * 0.45))),
    ]
    seen_mf_fps: set[str] = set()
    filter_stats = Counter()
    train_jobs: list[tuple] = []
    train_job_fps: dict[str, str | None] = {}

    for sub_name, pref, quota in sub_quotas:
        sub_dir = CLEAN_ROOT / sub_name
        man_p = sub_dir / "manifest.json"
        if not sub_dir.is_dir():
            continue
        entries = []
        if man_p.is_file():
            for ent in json.loads(man_p.read_text(encoding="utf-8")):
                entries.append((sub_dir / ent["file"], str(ent.get("file", "")), str(ent.get("source", ""))))
        else:
            for xp in sorted(sub_dir.rglob("*.musicxml")):
                entries.append((xp, xp.name, str(xp)))
        rng.shuffle(entries)

        picked = 0
        for xp, fname, src_str in entries:
            if picked >= quota:
                break
            if not xp.is_file():
                continue
            low_f, low_s = fname.lower(), src_str.lower()
            nk_f = _norm_key(Path(fname).stem)
            nk_s = _norm_key(Path(src_str).stem) if src_str else ""
            if any(op in low_f or op in low_s for op in EXPLICIT_OPUS_BLOCKLIST):
                filter_stats[f"{sub_name}:blocked_opus"] += 1
                continue
            if any(lk in nk_f or (nk_s and lk in nk_s) for lk in locked_norm_stems):
                filter_stats[f"{sub_name}:blocked_locked_stem"] += 1
                continue
            if nk_f in ft_stems or (nk_s and nk_s in ft_stems) or any(wg in nk_f or (nk_s and wg in nk_s) for wg in ft_workgroups):
                filter_stats[f"{sub_name}:blocked_ft_meta"] += 1
                continue
            pid = _safe_pid(pref, f"{sub_name}/{fname}")
            if pid in val_pids or pid in known_bad:
                filter_stats[f"{sub_name}:skip_val_or_bad"] += 1
                continue
            n_pt = _fast_part_count(xp)
            if n_pt not in (2, 3):
                filter_stats[f"{sub_name}:skip_n_parts"] += 1
                continue
            fp = _musicxml_fingerprint(xp)
            if fp and fp in test_fps:
                filter_stats[f"{sub_name}:blocked_fp_test_leak"] += 1
                continue
            if fp and fp in seen_mf_fps:
                filter_stats[f"{sub_name}:dedup_mf_fp"] += 1
                continue
            if fp:
                seen_mf_fps.add(fp)
            font_name = _pick_font_deterministic(f"train:{pid}")
            train_jobs.append((
                pid, str(xp), "train", font_name, args.train_max_pages,
                args.target_h, args.max_w, args.max_tok_per_hand, args.max_v3_toks,
                rng.randint(1, 10_000_000),
            ))
            train_job_fps[pid] = fp
            filter_stats[f"{sub_name}:queued"] += 1
            picked += 1

    print(f"Queued {len(train_jobs)} multi-font train pieces | filters={dict(sorted(filter_stats.items()))}", flush=True)
    mf_train_recs, mf_train_errs = _run_jobs_chunked(train_jobs, args.workers, bad_pids_path, "TRAIN-MF", t0, chunk_sz=40)

    # 5. Locked val_v3_multifont from forever_test pieces already in val_pids (NEVER train!)
    rng_val = random.Random(args.seed + 99)
    rng_val.shuffle(ft_val_candidates)
    val_selected = ft_val_candidates[: args.val_pieces]
    font_names = [f for f, _w in NON_LEIPZIG_FONT_WEIGHTS]
    val_jobs: list[tuple] = []
    for i, (pid_v, xp_v) in enumerate(val_selected):
        font_v = font_names[i % len(font_names)]
        val_jobs.append((
            pid_v, str(xp_v), "val_multifont", font_v, args.val_max_pages,
            args.target_h, args.max_w, args.max_tok_per_hand, args.max_v3_toks,
            args.seed + 1000 + i,
        ))
    print(f"Queued {len(val_jobs)} locked multi-font val pieces (across {len(font_names)} fonts)", flush=True)
    mf_val_recs, mf_val_errs = _run_jobs_chunked(val_jobs, args.workers, bad_pids_path, "VAL-MF", t0, chunk_sz=24)

    # 6. Strict zero-leakage assertions
    all_train_recs = leipzig_train_recs + mf_train_recs
    tr_pids_out = {r["piece_id"] for r in all_train_recs}
    overlap = tr_pids_out & val_pids
    used_mf_train_fps = {train_job_fps[r["piece_id"]] for r in mf_train_recs if train_job_fps.get(r["piece_id"])}
    fp_test_overlap = used_mf_train_fps & test_fps
    assert not overlap, f"DATA LEAKAGE (piece_id): {overlap}"
    assert not fp_test_overlap, f"DATA LEAKAGE (fingerprint): {fp_test_overlap}"

    (OUT_ROOT / "train_v3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train_recs) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "val_v3_leipzig.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in leipzig_val_recs) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "val_v3_multifont.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mf_val_recs) + "\n", encoding="utf-8"
    )

    stats = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vocab_size": len(vocab),
        "leipzig_train_pairs": len(leipzig_train_recs),
        "dropped_leipzig_gt_maxlen": dropped_train_len,
        "multifont_train_pairs": len(mf_train_recs),
        "total_train_pairs": len(all_train_recs),
        "val_leipzig_pairs": len(leipzig_val_recs),
        "val_multifont_pairs": len(mf_val_recs),
        "train_pieces": len(tr_pids_out),
        "val_pieces": len(val_pids),
        "piece_overlap": len(overlap),
        "fp_test_overlap": len(fp_test_overlap),
        "train_by_font": dict(Counter(r.get("font", "Leipzig") for r in all_train_recs)),
        "val_multifont_by_font": dict(Counter(r.get("font", "?") for r in mf_val_recs)),
        "train_mf_skip_reasons": dict(mf_train_errs),
        "val_mf_skip_reasons": dict(mf_val_errs),
        "max_w": args.max_w,
        "max_v3_toks": args.max_v3_toks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V3-NEXT2D 8-FONT DATASET DONE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
