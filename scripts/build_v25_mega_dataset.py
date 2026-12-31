"""build_v25_mega_dataset.py — 融合 D:/omr_data/clean 3,400 份新谱构建 DelightOMR v2.5-Mega 大谱表训练集。

4 层防泄漏与跨目录去重:
1. forever_test 元数据屏蔽: 排除 manifest_master.jsonl 中所有 forever_test 的 piece_id / src_path stem / work_group;
2. 锁定 eval_pool + eval_sources + 古典/肖邦作品号前缀黑名单 (双查 file 与 source);
3. 音乐内容指纹去重 (_musicxml_fingerprint): 前 48 个非休止非倚音 (step, alter, octave) SHA-1 指纹，
   拦截不同版本/不同命名的锁定测试曲，并跳过与现有 v25_pro 及 clean 各子目录间重复的曲目;
4. 锁定验证集与完全一致的 278 词表 (直接复制 delightomr_v25_grand/{vocab.json, val_grand.jsonl})，
   断言 piece_overlap == 0 且 fp_test_overlap == 0!
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.v25_grand import encode_grand_tokens  # noqa: E402
from scripts.audit_lock import HARD_EXCLUDED_SUBSTRINGS, LOCK_PATH  # noqa: E402
from scripts.build_v2_measures import _parse_svg_measure_staff_boxes  # noqa: E402

SRC_V25 = Path(rstr(DATA_ROOT / "delightomr_v25_grand"))
SRC_PRO = Path(rstr(DATA_ROOT / "delightomr_v25_pro"))
MANIFEST_MASTER = Path(rstr(DATA_ROOT / r"dataset_v3\manifest_master.jsonl"))
CLEAN_ROOT = Path(rstr(DATA_ROOT / "clean"))
OUT_ROOT = Path(rstr(DATA_ROOT / "delightomr_v25_mega"))

EXPLICIT_OPUS_BLOCKLIST = (
    "001-1", "028-1", "028_", "050-", "051-", "052-",
    "mazurka-50", "mazurka-51", "mazurka-52",
    "prelude28-02", "prelude28-03", "prelude28-04",
    "artfugue", "bwv1080", "goldberg", "bwv988", "mikrokosmos",
    "wtc1f01", "wtc1f03", "wtc1f04",
    "sonata01-", "sonata12-", "quartet01-",
    "chor001", "chor002", "chor003", "chor004", "chor005",
    "chor006", "chor007", "chor008", "chor009", "chor010",
)


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _safe_pid(prefix: str, rel_str: str) -> str:
    stem = Path(rel_str).stem
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:42] or "piece"
    h6 = hashlib.sha1(rel_str.encode("utf-8", errors="ignore")).hexdigest()[:6]
    return f"{prefix}_{clean}_{h6}"


def _fast_part_count(xml_path: Path) -> int:
    """Fast XML <score-part> count via iterparse without loading full DOM or music21."""
    cnt = 0
    try:
        for _ev, el in ET.iterparse(str(xml_path), events=("end",)):
            tag = el.tag.split("}")[-1]
            if tag == "score-part":
                cnt += 1
                el.clear()
            elif tag == "part-list":
                break
            elif tag == "part":
                break
    except Exception:
        return -1
    return cnt


def _musicxml_fingerprint(xml_path: Path, n_notes: int = 48) -> str | None:
    """Extract SHA-1 fingerprint of first n_notes (step, alter, octave) from first <part>."""
    seq: list[tuple[str, int, int]] = []
    in_first_part = False
    try:
        for ev, el in ET.iterparse(str(xml_path), events=("start", "end")):
            tag = el.tag.split("}")[-1]
            if ev == "start" and tag == "part":
                if not in_first_part:
                    in_first_part = True
                else:
                    break
            elif ev == "end" and in_first_part:
                if tag == "part":
                    break
                if tag == "note":
                    has_rest = False
                    has_grace = False
                    pitch_el = None
                    for ch in el:
                        ct = ch.tag.split("}")[-1]
                        if ct == "rest":
                            has_rest = True
                            break
                        if ct == "grace":
                            has_grace = True
                            break
                        if ct == "pitch":
                            pitch_el = ch
                    if not has_rest and not has_grace and pitch_el is not None:
                        step = ""
                        alter = 0
                        octave = 0
                        for pc in pitch_el:
                            pt = pc.tag.split("}")[-1]
                            if pt == "step" and pc.text:
                                step = pc.text.strip().upper()
                            elif pt == "alter" and pc.text:
                                try:
                                    alter = int(round(float(pc.text.strip())))
                                except Exception:
                                    alter = 0
                            elif pt == "octave" and pc.text:
                                try:
                                    octave = int(pc.text.strip())
                                except Exception:
                                    octave = 0
                        if step:
                            seq.append((step, alter, octave))
                            if len(seq) >= n_notes:
                                break
                    el.clear()
    except Exception:
        return None
    if len(seq) < 12:
        return None
    return hashlib.sha1(repr(seq).encode("utf-8")).hexdigest()[:16]


def _krn_fingerprint(krn_path: Path, n_notes: int = 48) -> str | None:
    try:
        from music21 import converter
        sc = converter.parse(str(krn_path))
        if not sc.parts:
            return None
        seq: list[tuple[str, int, int]] = []
        for el in sc.parts[0].recurse().notes:
            if el.isRest or el.duration.isGrace:
                continue
            ps = el.pitches if hasattr(el, "pitches") else [el.pitch]
            for p in ps:
                alt = int(round(float(p.accidental.alter))) if p.accidental is not None else 0
                seq.append((p.step.upper(), alt, int(p.octave)))
                if len(seq) >= n_notes:
                    break
            if len(seq) >= n_notes:
                break
        if len(seq) < 12:
            return None
        return hashlib.sha1(repr(seq).encode("utf-8")).hexdigest()[:16]
    except Exception:
        return None


def _process_piece_mega(args_t: tuple[str, str, int, int, int, int, int]) -> tuple[str, list[dict], str | None]:
    pid, xml_str, max_pages, target_h, max_w, max_tok_per_hand, max_joint_toks = args_t
    try:
        from music21 import clef as m21clef, converter, key as m21key, meter as m21meter
        from omr.io import ensure_ascii, make_toolkit, svg_str_to_gray
        from omr.v2_tokenizer import clef_to_tok, encode_measure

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
    ap.add_argument("--chopin-max-pages", type=int, default=12)
    ap.add_argument("--kernscores-max-pages", type=int, default=8)
    ap.add_argument("--lieder-max-pages", type=int, default=4)
    ap.add_argument("--target-h", type=int, default=128)
    ap.add_argument("--max-w", type=int, default=640)
    ap.add_argument("--max-tok-per-hand", type=int, default=192)
    ap.add_argument("--max-joint-toks", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--single-piece-json", type=str, default="", help="Internal flag: process one piece in isolated subprocess.")
    args = ap.parse_args()

    if args.single_piece_json:
        j = tuple(json.loads(args.single_piece_json))
        pid_s, recs_s, err_s = _process_piece_mega(j)
        out_f = OUT_ROOT / "_single_tmp.json"
        out_f.write_text(json.dumps({"pid": pid_s, "recs": recs_s, "err": err_s}, ensure_ascii=False), encoding="utf-8")
        return

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Layer 4: locked validation set & identical 278 vocab
    shutil.copy2(SRC_V25 / "vocab.json", OUT_ROOT / "vocab.json")
    shutil.copy2(SRC_V25 / "val_grand.jsonl", OUT_ROOT / "val_grand.jsonl")

    val_pids = {
        json.loads(ln)["piece_id"]
        for ln in (OUT_ROOT / "val_grand.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    base_train_lines = [
        ln for ln in (SRC_PRO / "train_grand.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    base_train_recs = [json.loads(ln) for ln in base_train_lines]
    base_train_pids = {r["piece_id"] for r in base_train_recs}

    # Layer 1: forever_test metadata from manifest_master.jsonl
    ft_pids: set[str] = set(val_pids)
    ft_stems: set[str] = set()
    ft_workgroups: set[str] = set()
    ft_xmls: list[Path] = []
    tr_xmls: list[Path] = []
    if MANIFEST_MASTER.is_file():
        for ln in MANIFEST_MASTER.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sp = str(r.get("split", ""))
            xp = Path(r.get("musicxml", "")) if r.get("musicxml") else None
            if sp == "forever_test":
                if r.get("piece_id"):
                    ft_pids.add(str(r["piece_id"]))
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
            elif sp == "train_pool" and r.get("piece_id") in base_train_pids and xp and xp.is_file():
                tr_xmls.append(xp)

    # Layer 2: locked eval_pool + eval_sources + explicit opus blocklist
    locked_norm_stems: set[str] = {_norm_key(x) for x in HARD_EXCLUDED_SUBSTRINGS}
    if LOCK_PATH.is_file():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        for rel in list(lock.get("eval_sources", {})) + list(lock.get("eval_pool", {})):
            nk = _norm_key(Path(rel).stem)
            if len(nk) >= 5:
                locked_norm_stems.add(nk)

    # Layer 3: musical-content fingerprints for forever_test + eval_pool/eval_sources + existing train
    print("Layer 1-3: computing anti-leakage & dedup fingerprints...", flush=True)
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
            if ext in (".xml", ".musicxml"):
                fp = _musicxml_fingerprint(f)
            elif ext == ".krn":
                fp = _krn_fingerprint(f)
            else:
                fp = None
            if fp:
                test_fps.add(fp)

    seen_train_fps: set[str] = set()
    for xp in tr_xmls:
        fp = _musicxml_fingerprint(xp)
        if fp:
            seen_train_fps.add(fp)
    print(
        f"  test_fps={len(test_fps)} | existing_train_fps={len(seen_train_fps)} "
        f"| ft_stems={len(ft_stems)} | locked_stems={len(locked_norm_stems)} | {time.time() - t0:.1f}s",
        flush=True,
    )

    # Scan D:\omr_data\clean\{chopin, kernscores, lieder}
    sub_cfgs = [
        ("chopin", "cln_chopin", args.chopin_max_pages),
        ("kernscores", "cln_kern", args.kernscores_max_pages),
        ("lieder", "cln_lieder", args.lieder_max_pages),
    ]
    filter_stats = Counter()
    jobs: list[tuple[str, str, int, int, int, int, int]] = []
    job_fps: dict[str, str | None] = {}
    job_src_group: dict[str, str] = {}

    for sub_name, pref, max_pg in sub_cfgs:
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

        for xp, fname, src_str in entries:
            if not xp.is_file():
                continue
            low_f = fname.lower()
            low_s = src_str.lower()
            nk_f = _norm_key(Path(fname).stem)
            nk_s = _norm_key(Path(src_str).stem) if src_str else ""

            # Layer 2 explicit opus blocklist
            if any(op in low_f or op in low_s for op in EXPLICIT_OPUS_BLOCKLIST):
                filter_stats[f"{sub_name}:blocked_opus"] += 1
                continue
            if any(lk in nk_f or (nk_s and lk in nk_s) for lk in locked_norm_stems):
                filter_stats[f"{sub_name}:blocked_locked_stem"] += 1
                continue
            # Layer 1 forever_test stem / work_group check
            if nk_f in ft_stems or (nk_s and nk_s in ft_stems) or any(wg in nk_f or (nk_s and wg in nk_s) for wg in ft_workgroups):
                filter_stats[f"{sub_name}:blocked_ft_meta"] += 1
                continue
            # Fast XML part-count filter (only 2-staff piano / 3-staff accompaniment)
            n_pt = _fast_part_count(xp)
            if n_pt not in (2, 3):
                filter_stats[f"{sub_name}:skip_n_parts_{n_pt}"] += 1
                continue
            # Layer 3 content fingerprint anti-leakage + cross-folder dedup
            fp = _musicxml_fingerprint(xp)
            if fp and fp in test_fps:
                filter_stats[f"{sub_name}:blocked_fp_test_leak"] += 1
                continue
            if fp and fp in seen_train_fps:
                filter_stats[f"{sub_name}:dedup_fp_dup"] += 1
                continue
            if fp:
                seen_train_fps.add(fp)

            pid = _safe_pid(pref, f"{sub_name}/{fname}")
            if pid in val_pids or pid in base_train_pids:
                filter_stats[f"{sub_name}:skip_pid_col"] += 1
                continue
            jobs.append((pid, str(xp), max_pg, args.target_h, args.max_w, args.max_tok_per_hand, args.max_joint_toks))
            job_fps[pid] = fp
            job_src_group[pid] = sub_name
            filter_stats[f"{sub_name}:queued"] += 1

    print(f"Filter summary ({len(jobs)} new pieces queued): {dict(sorted(filter_stats.items()))}", flush=True)

    from omr.io import make_toolkit
    _wtk = make_toolkit(120)
    del _wtk

    new_recs: list[dict] = []
    errors = Counter()
    done = 0
    bad_pids_path = OUT_ROOT / "bad_verovio_pids.txt"
    bad_pids: set[str] = set()
    if bad_pids_path.is_file():
        bad_pids = {ln.strip() for ln in bad_pids_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def _run_isolated(job_t) -> tuple[str, list[dict], str | None]:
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
                timeout=60,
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

    chunk_sz = 50
    for c_start in range(0, len(jobs), chunk_sz):
        chunk = [j for j in jobs[c_start : c_start + chunk_sz] if j[0] not in bad_pids]
        skipped_known = len(jobs[c_start : c_start + chunk_sz]) - len(chunk)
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
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(_process_piece_mega, j): j[0] for j in chunk}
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
                f"  [CRASH-PROOF] BrokenProcessPool in chunk {c_start}..{c_start+len(chunk)} "
                f"(saved {len(chunk_done_pids)}/{len(chunk)}); isolating remaining pieces...",
                flush=True,
            )
        if pool_broken:
            rem_jobs = [j for j in chunk if j[0] not in chunk_done_pids]
            for j in rem_jobs:
                pid_r, recs, err = _run_isolated(j)
                chunk_done_pids.add(pid_r)
                if err:
                    print(f"    [ISOLATED SKIP] {pid_r}: {err}", flush=True)
                    chunk_errs[err.split("=")[0]] += 1
                elif recs:
                    chunk_recs.extend(recs)

        new_recs.extend(chunk_recs)
        errors.update(chunk_errs)
        done += len(chunk_done_pids)
        if done % 100 < chunk_sz or done >= len(jobs):
            print(
                f"  Progress {done}/{len(jobs)} | new_pairs={len(new_recs)} "
                f"| total_est={len(base_train_recs) + len(new_recs)} | skipped={sum(errors.values())} "
                f"| {time.time() - t0:.1f}s",
                flush=True,
            )

    all_train_recs = base_train_recs + new_recs
    tr_pids_out = {r["piece_id"] for r in all_train_recs}
    overlap = tr_pids_out & val_pids
    used_new_fps = {job_fps[r["piece_id"]] for r in new_recs if job_fps.get(r["piece_id"])}
    fp_test_overlap = used_new_fps & test_fps
    assert not overlap, f"DATA LEAKAGE (piece_id): {overlap}"
    assert not fp_test_overlap, f"DATA LEAKAGE (fingerprint): {fp_test_overlap}"

    (OUT_ROOT / "train_grand.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_train_recs) + "\n",
        encoding="utf-8",
    )
    stats = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_pro_pairs": len(base_train_recs),
        "new_clean_pairs": len(new_recs),
        "total_train_pairs": len(all_train_recs),
        "val_pairs_locked": sum(1 for ln in (OUT_ROOT / "val_grand.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()),
        "train_pieces": len(tr_pids_out),
        "val_pieces": len(val_pids),
        "piece_overlap": len(overlap),
        "fp_test_overlap": len(fp_test_overlap),
        "train_by_prefix": dict(Counter("_".join(r["piece_id"].split("_")[:2]) if r["piece_id"].startswith("cln_") else r["piece_id"].split("_")[0] for r in all_train_recs)),
        "train_by_kind": dict(Counter(r["kind"] for r in all_train_recs)),
        "filter_stats": dict(sorted(filter_stats.items())),
        "skip_reasons": dict(errors),
        "pages_cfg": {
            "chopin": args.chopin_max_pages,
            "kernscores": args.kernscores_max_pages,
            "lieder": args.lieder_max_pages,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V2.5-MEGA DATASET DONE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
