"""omr.v2_infer — DelightOMR v2 整页端到端推理与 v1+v2 混合仲裁器。

复用 v1 的高精度谱线/系统/小节线/谱首(谱号/调号/拍号)几何切分，
把每个 (system, measure, staff) 小节裁图送入 DelightOMR v2 序列模型批量解码，
并严格按全局拍位 global_beat 拼回多声部标准 music21 Score。

混合仲裁策略 (reconstruct_score_hybrid):
- 每个 (system, measure, staff) 若 v2 裁图宽度 <= max_w 且解码结果非空且满足拍数守恒(|sum - ts_beats| <= 0.02)，
  优先采用 v2 端到端结果（天然规避符杠漏检、声部拆分假休止与错拍）；
- 否则平滑回退到 v1 几何重建小节（保留完整延音线/跳音/力度层）。
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch
from music21 import (
    clef as m21clef,
    key as m21key,
    layout as m21layout,
    meter as m21meter,
    note as m21note,
    stream as m21stream,
)

from omr.reconstruct import (
    PITCH_CLEFS,
    _apply_system_special_barlines,
    _assign_symbols_to_staves,
    _binarize_dark,
    _classify_barline_geom,
    _detect_key_signature_change,
    _detect_trailing_cautionary_key_change,
    _norm_det,
    _parse_timesig_digits,
    _safe_ql,
    detect_barlines_geom,
    detect_staff_lines_subpixel,
    group_systems_and_parts,
    make_clef_tuple,
    make_m21_clef,
    reattach_expressions_after_swap,
    reconstruct_score,
    segment_measures,
    _normalize_score_accidentals,
)
from omr.v2_model import MeasureSeqNet, _voice1_dur_sum
from omr.v2_tokenizer import BOS_TOK, Vocab, clef_to_tok, decode_measure, tok_to_clef


def load_v2_bundle(ckpt_path: str | Path, vocab_path: str | Path, device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(vocab_path)
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = MeasureSeqNet(
        vocab_size=int(ck.get("vocab_size", len(vocab))),
        pad_id=int(ck.get("pad_id", vocab.pad_id)),
        d_model=int(ck.get("d_model", 256)),
        nhead=8,
        num_decoder_layers=int(ck.get("layers", 4)),
        dim_ff=int(ck.get("d_model", 256)) * 4,
        dropout=0.0,
        horiz_stride=int(ck.get("horiz_stride", 8)),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, vocab, device


def _clef_tuple_to_tok(cl_tuple) -> str:
    name, c4 = cl_tuple
    if name == "clefF":
        return "CLEF:F"
    if name == "clefC":
        if c4 == 0:
            return "CLEF:C0"
        if c4 == 6:
            return "CLEF:C6"
        return "CLEF:C4"
    return "CLEF:G"


def _decode_crop_batch(
    crops_info: list[tuple[np.ndarray, str, int, str, float]],
    v2_model: MeasureSeqNet,
    vocab: Vocab,
    device: torch.device,
    beam_size: int = 3,
    max_len: int = 192,
    batch_size: int = 32,
) -> list[list[str]]:
    """crops_info items: (resized_gray_128xW, clef_tok, key_sharps, ts_str, ts_beats)."""
    hs = getattr(v2_model, "horiz_stride", 8)
    all_toks: list[list[str]] = []
    for start in range(0, len(crops_info), batch_size):
        chunk = crops_info[start : start + batch_size]
        max_w_raw = max(c[0].shape[1] for c in chunk)
        max_w = int(math.ceil(max_w_raw / float(hs)) * hs)
        B = len(chunk)
        imgs = torch.zeros((B, 1, 128, max_w), dtype=torch.float32, device=device)
        t_mem = max_w // hs
        mem_pad = torch.ones((B, t_mem), dtype=torch.bool, device=device)
        prompts = []
        ts_list = []
        for i, (im, clef_t, key_k, ts_s, ts_b) in enumerate(chunk):
            w = im.shape[1]
            imgs[i, 0, :, :w] = torch.from_numpy(1.0 - im.astype(np.float32) / 255.0)
            valid_t = max(1, int(math.ceil(w / float(hs))))
            mem_pad[i, : min(t_mem, valid_t)] = False
            key_tok = f"KEY:{max(-7, min(7, int(key_k)))}"
            ts_tok = f"TS:{ts_s}"
            p_ids = [
                vocab.bos_id,
                vocab.stoi.get(clef_t, vocab.unk_id),
                vocab.stoi.get(key_tok, vocab.unk_id),
                vocab.stoi.get(ts_tok, vocab.unk_id),
            ]
            prompts.append(p_ids)
            ts_list.append(ts_b)
        prompt_t = torch.tensor(prompts, dtype=torch.long, device=device)
        if beam_size > 1:
            gen_ids = v2_model.generate_beam(
                imgs, prompt_t, vocab, ts_beats=ts_list,
                beam_size=beam_size, max_len=max_len, eos_id=vocab.eos_id,
                mem_pad_mask=mem_pad,
            )
        else:
            gen_ids = v2_model.generate(
                imgs, prompt_t, max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
            ).cpu().tolist()
        for seq_ids in gen_ids:
            all_toks.append(vocab.decode(seq_ids, stop_at_eos=True))
    return all_toks


def _measure_v1_dur(m_obj: m21stream.Measure) -> float:
    if m_obj.voices:
        return float(m_obj.voices[0].highestTime)
    return float(m_obj.highestTime)


def _should_swap_measure(
    has_notes: bool,
    dec_dur: float,
    v1_dur: float,
    target_beats: float,
    beat_gate: str = "strict",
) -> bool:
    if not has_notes:
        return False
    if beat_gate == "none":
        return True
    dec_exact = abs(dec_dur - target_beats) <= 0.025
    if dec_exact:
        return True
    if beat_gate == "soft":
        if dec_dur > target_beats + 0.025:
            return False
        v1_exact = abs(v1_dur - target_beats) <= 0.025
        return (not v1_exact) and (abs(dec_dur - target_beats) <= abs(v1_dur - target_beats) + 0.025)
    return False


def _measure_ok_for_beats(m_obj: m21stream.Measure, toks: list[str], target_beats: float) -> bool:
    if not list(m_obj.flatten().notesAndRests):
        return False
    dur_sum = _voice1_dur_sum(toks)
    return abs(dur_sum - target_beats) <= 0.025


def _extract_v2_measures(
    gray: np.ndarray,
    dets: list[dict],
    v2_model: MeasureSeqNet,
    vocab: Vocab,
    device: torch.device,
    default_time_sig: tuple[int, int] = (4, 4),
    initial_state: dict | None = None,
    beam_size: int = 3,
    target_h: int = 128,
    max_w: int = 640,
    measure_eff_beats: dict[int, float] | None = None,
):
    """Extract & decode all (sys_idx, meas_num, part_idx) measures on a page using v2."""
    norm_dets = [_norm_det(d) for d in dets]
    staff_raw = [d for d in norm_dets if d["cls"] == "staff"]
    if not staff_raw:
        return None
    dark = _binarize_dark(gray) if gray is not None and gray.size > 0 else None
    staves = [detect_staff_lines_subpixel(gray, sb) for sb in staff_raw]
    barlines = [d for d in norm_dets if d["cls"] == "barline"]
    braces = [d for d in norm_dets if d["cls"] == "brace"]
    systems, _ = group_systems_and_parts(staves, braces, barlines, dark=dark)
    if not systems:
        return None

    n_parts = max(len(sst) for sst in systems)
    init_ps = initial_state.get("part_state") if initial_state else None
    if init_ps:
        part_state = [
            {**dict(init_ps[min(pi, len(init_ps) - 1)]), "cancel_fifths": init_ps[min(pi, len(init_ps) - 1)].get("cancel_fifths")}
            for pi in range(n_parts)
        ]
    else:
        part_state = [
            {"clef": ("clefG" if pi == 0 else "clefF", None), "key_sharps": 0, "cancel_fifths": None, "time_sig": default_time_sig}
            for pi in range(n_parts)
        ]
    pending_next_sys_ks: list[tuple[int, int | None] | None] = [None] * n_parts

    sym_pool = [d for d in norm_dets if d["cls"] not in ("staff", "brace", "barline")]
    staff_dets_by_sys, _st, _bm, _fl, sys_expr_by_sys = _assign_symbols_to_staves(systems, sym_pool, dark)

    H, W = gray.shape
    crops_info = []
    crop_meta = []  # (g_meas_num, si, sys_idx, mi_local, clef_tup, ks, ts_tuple, meas_beats)
    layout_records = []  # per measure across page
    sys_bar_meta: dict[int, dict] = {}
    has_mid_clef: set[tuple[int, int]] = set()
    score_meas_idx = 0

    for sys_idx, sys_st in enumerate(systems):
        sys_d = float(np.median([s["d_staff"] for s in sys_st]))
        sy1_b = min(s["y_top"] for s in sys_st)
        sy2_b = max(s["y_bottom"] for s in sys_st)
        bar_y1, bar_y2 = sy1_b - 2.0 * sys_d, sy2_b + 2.0 * sys_d
        staff_dets = staff_dets_by_sys[sys_idx]
        sys_nh = [x for sl in staff_dets for x in sl if x["cls"].startswith("notehead")]
        sys_hdr = [x for sl in staff_dets for x in sl if x["cls"].startswith(("clef", "key", "timeSig"))]
        sys_repeat_dots = [x for x in sys_expr_by_sys[sys_idx] if x["cls"] == "repeatDot"]
        geom_bars = detect_barlines_geom(gray, sys_st, sys_nh, sys_hdr, dark=dark)
        yolo_bars = [b for b in barlines if b.get("conf", 1.0) >= 0.45 and b["y2"] >= bar_y1 and b["y1"] <= bar_y2]
        measures_x = segment_measures(sys_st, geom_bars + yolo_bars)
        if not measures_x:
            continue
        sys_kept_mx: list[tuple[float, float]] = []
        sys_hdr_end_x: float | None = None
        sys_pop_open_rep = False

        sys_ts = part_state[0]["time_sig"]
        sys_start_consumed_ks: list[set[int]] = [set() for _ in sys_st]
        sys_trailing_ks_updated: list[bool] = [False] * n_parts
        for si, st in enumerate(sys_st):
            ts_c = [x for x in staff_dets[si] if x["cls"].startswith("timeSig") and x["cx"] < measures_x[0][1]]
            pts = _parse_timesig_digits(ts_c, st)
            if pts:
                part_state[si]["time_sig"] = pts
                if si == 0:
                    sys_ts = pts
            if pending_next_sys_ks[si] is not None:
                p_ks, p_cancel = pending_next_sys_ks[si]
                part_state[si]["key_sharps"] = p_ks
                part_state[si]["cancel_fifths"] = p_cancel
                pending_next_sys_ks[si] = None
            prev_ks = int(part_state[si]["key_sharps"])
            new_ks, cancel_f, c_ids = _detect_key_signature_change(
                staff_dets[si], st, measures_x[0][0], measures_x[0][1],
                prev_ks, is_system_start=True,
            )
            sys_start_consumed_ks[si] = c_ids
            if new_ks is not None:
                part_state[si]["key_sharps"] = new_ks
                if cancel_f is not None or new_ks != prev_ks:
                    part_state[si]["cancel_fifths"] = cancel_f
            cl_lim = min(measures_x[0][1], measures_x[0][0] + 8 * st["d_staff"])
            cl_c = sorted(
                [x for x in staff_dets[si] if x["cls"] in PITCH_CLEFS and float(x.get("conf", 1.0)) >= 0.35 and x["cx"] < cl_lim],
                key=lambda x: x["cx"],
            )
            if cl_c:
                part_state[si]["clef"] = make_clef_tuple(cl_c[0], st)

        for mi_local, (mx1, mx2) in enumerate(measures_x):
            # 过滤系统末尾/句首的空警告性调号窄格(<5*d 且无任何音符/休止)，防止全页小节错位 1 小节！
            if (mx2 - mx1) < 5.0 * sys_d:
                has_ev = any(
                    mx1 <= x["cx"] < mx2 and (x["cls"].startswith("notehead") or x["cls"].startswith("rest"))
                    for si in range(len(sys_st))
                    for x in staff_dets[si]
                )
                if not has_ev:
                    if not sys_kept_mx:
                        bt_p = _classify_barline_geom(dark, sys_st, mx2, sys_d, sys_repeat_dots, sys_nh)
                        if bt_p in ("repeat_start", "repeat_both"):
                            sys_pop_open_rep = True
                    else:
                        for si, st in enumerate(sys_st):
                            prev_ks = int(part_state[si]["key_sharps"])
                            new_ks, cancel_f, _c_ids = _detect_key_signature_change(
                                staff_dets[si], st, mx1, mx2, prev_ks, is_system_start=False,
                            )
                            if new_ks is not None and new_ks != prev_ks:
                                part_state[si]["key_sharps"] = new_ks
                                part_state[si]["cancel_fifths"] = cancel_f
                                sys_trailing_ks_updated[si] = True
                    continue
            if not sys_kept_mx:
                hdr_cands = [
                    float(hb["x2"]) for si_h in range(len(sys_st))
                    for hb in staff_dets[si_h]
                    if mx1 <= float(hb["cx"]) < mx2 and hb["cls"].startswith(("clef", "key", "timeSig"))
                ]
                sys_hdr_end_x = max(hdr_cands) if hdr_cands else (mx1 + 4.0 * sys_d)
            sys_kept_mx.append((mx1, mx2))
            g_meas_num = score_meas_idx + sum(1 for r in layout_records if r[1] == sys_idx) + 1
            for si, st in enumerate(sys_st):
                ts_m = [x for x in staff_dets[si] if x["cls"].startswith("timeSig") and mx1 <= x["cx"] < mx2]
                pm = _parse_timesig_digits(ts_m, st)
                if pm and (mi_local > 0 or pm != sys_ts):
                    sys_ts = pm
                    for pi2 in range(n_parts):
                        part_state[pi2]["time_sig"] = sys_ts
                    break
            cl_in_bar_by_staff: list[list[dict]] = [[] for _ in sys_st]
            for si, st in enumerate(sys_st):
                d_s = st["d_staff"]
                c_ks_ids: set[int] = set(sys_start_consumed_ks[si]) if mi_local == 0 else set()
                if mi_local > 0:
                    prev_ks = int(part_state[si]["key_sharps"])
                    new_ks, cancel_f, c_ids = _detect_key_signature_change(
                        staff_dets[si], st, mx1, mx2, prev_ks, is_system_start=False,
                    )
                    c_ks_ids |= c_ids
                    if new_ks is not None and new_ks != prev_ks:
                        part_state[si]["key_sharps"] = new_ks
                        part_state[si]["cancel_fifths"] = cancel_f
                hdr_b = [
                    x for x in staff_dets[si]
                    if mx1 <= x["cx"] < mx2 and (x["cls"].startswith(("timeSig", "key")) or id(x) in c_ks_ids)
                ]
                if mi_local == 0:
                    hdr_end_x = max([mx1 + 6.0 * d_s] + [float(hb["x2"]) for hb in hdr_b if float(hb["cx"]) < mx1 + 16.0 * d_s])
                elif c_ks_ids:
                    hdr_end_x = max([mx1 - 1.0] + [float(hb["x2"]) for hb in hdr_b if id(hb) in c_ks_ids])
                else:
                    hdr_end_x = mx1 - 1.0
                cl_in_bar = sorted(
                    [
                        x for x in staff_dets[si]
                        if mx1 <= x["cx"] < mx2 and float(x["cx"]) > hdr_end_x + 0.5 * d_s
                        and x["cls"] in PITCH_CLEFS and float(x.get("conf", 1.0)) >= 0.45
                        and not any(abs(x["cx"] - hb["cx"]) <= 1.2 * d_s and abs(x["cy"] - hb["cy"]) <= 2.2 * d_s for hb in hdr_b)
                    ],
                    key=lambda x: x["cx"],
                )
                cl_in_bar_by_staff[si] = cl_in_bar
                if cl_in_bar:
                    ev_xs = [
                        float(x["cx"]) for x in staff_dets[si]
                        if mx1 <= x["cx"] < mx2 and (x["cls"].startswith("notehead") or x["cls"].startswith("rest"))
                    ]
                    if mi_local > 0 and (not ev_xs or float(cl_in_bar[0]["cx"]) < min(ev_xs)):
                        part_state[si]["clef"] = make_clef_tuple(cl_in_bar[0], st)
                    if ev_xs and any(min(ev_xs) < float(c_d["cx"]) < max(ev_xs) - 0.3 * d_s for c_d in cl_in_bar):
                        has_mid_clef.add((si, g_meas_num))
            num, den = sys_ts
            meas_beats = num * (4.0 / den)
            target_beats = meas_beats
            if measure_eff_beats and g_meas_num in measure_eff_beats:
                eb = float(measure_eff_beats[g_meas_num])
                if 0.25 <= eb < meas_beats - 0.05:
                    target_beats = eb
            layout_records.append((g_meas_num, sys_idx, mi_local, len(sys_st), sys_ts, target_beats, [dict(ps) for ps in part_state]))
            for ps in part_state:
                ps["cancel_fifths"] = None

            for si, st in enumerate(sys_st):
                d = st["d_staff"]
                pad_x = 0.45 * d
                pad_y = 2.0 * d
                cx1 = max(0, int(round(mx1 - pad_x)))
                cx2 = min(W, int(round(mx2 + pad_x)))
                cy1 = max(0, int(round(st["y_top"] - pad_y)))
                cy2 = min(H, int(round(st["y_bottom"] + pad_y)))
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < 32 or ch < 24:
                    continue
                scale = target_h / float(ch)
                new_w = max(16, int(round(cw * scale)))
                if new_w > max_w:
                    continue
                crop = cv2.resize(gray[cy1:cy2, cx1:cx2], (new_w, target_h), interpolation=cv2.INTER_AREA)
                clef_tup = part_state[si]["clef"]
                ks_v = int(part_state[si]["key_sharps"])
                crops_info.append((crop, _clef_tuple_to_tok(clef_tup), ks_v, f"{num}/{den}", target_beats))
                crop_meta.append((g_meas_num, si, sys_idx, mi_local, clef_tup, ks_v, (num, den), target_beats))
            # Update clef after decoding for any mid-measure or end-of-bar cautionary clef past the header
            for si, st in enumerate(sys_st):
                if cl_in_bar_by_staff[si]:
                    part_state[si]["clef"] = make_clef_tuple(cl_in_bar_by_staff[si][-1], st)
        sys_bar_meta[sys_idx] = {
            "sys_st": sys_st,
            "kept_mx": sys_kept_mx,
            "sys_d": sys_d,
            "repeat_dots": sys_repeat_dots,
            "sys_nh": sys_nh,
            "hdr_end_x": sys_hdr_end_x,
            "pop_open_rep": sys_pop_open_rep,
        }
        if sys_kept_mx:
            last_mx1, last_mx2 = sys_kept_mx[-1]
            for si, st in enumerate(sys_st):
                if sys_trailing_ks_updated[si]:
                    continue
                c_ks, c_cancel = _detect_trailing_cautionary_key_change(
                    staff_dets[si], st, last_mx1, last_mx2, int(part_state[si]["key_sharps"]),
                )
                if c_ks is not None and c_ks != int(part_state[si]["key_sharps"]):
                    pending_next_sys_ks[si] = (c_ks, c_cancel)
        score_meas_idx += sum(1 for r in layout_records if r[1] == sys_idx)

    decoded_map: dict[tuple[int, int], tuple[m21stream.Measure, list[str], float]] = {}
    if crops_info:
        all_toks = _decode_crop_batch(crops_info, v2_model, vocab, device, beam_size=beam_size)
        for meta, toks in zip(crop_meta, all_toks):
            g_meas_num, si, _sidx, _mil, _ctup, _ks, _ts, mb = meta
            m_obj = decode_measure(toks, measure_number=g_meas_num)
            decoded_map[(si, g_meas_num)] = (m_obj, toks, mb)

    return n_parts, part_state, layout_records, decoded_map, has_mid_clef, dark, sys_bar_meta


def reconstruct_score_v2(
    gray: np.ndarray,
    dets: list[dict],
    v2_model: MeasureSeqNet,
    vocab: Vocab,
    device: torch.device,
    default_time_sig: tuple[int, int] = (4, 4),
    initial_state: dict | None = None,
    beam_size: int = 3,
    target_h: int = 128,
    max_w: int = 640,
    measure_eff_beats: dict[int, float] | None = None,
) -> tuple[m21stream.Score, dict]:
    ext = _extract_v2_measures(
        gray, dets, v2_model, vocab, device,
        default_time_sig=default_time_sig, initial_state=initial_state,
        beam_size=beam_size, target_h=target_h, max_w=max_w,
        measure_eff_beats=measure_eff_beats,
    )
    if ext is None:
        sc = m21stream.Score()
        sc.append(m21stream.Part())
        return sc, {"measures": 0, "notes": 0, "final_state": initial_state or {"part_state": [], "has_explicit_ts": False}}

    n_parts, part_state, layout_records, decoded_map, _has_mid, dark, sys_bar_meta = ext
    parts = [m21stream.Part(id=f"P{pi + 1}") for pi in range(n_parts)]
    rendered_clef = [None] * n_parts
    rendered_ks = [None] * n_parts
    rendered_ts = [None] * n_parts
    global_beat = Fraction(0, 1)
    total_notes = 0
    v2_ok = 0
    total_sp_bars = 0
    sys_pm_buf: dict[int, list[list[m21stream.Measure]]] = {}

    for g_meas_num, sys_idx, mi_local, _n_st, sys_ts, meas_beats, ps_snap in layout_records:
        mdur = _safe_ql(meas_beats)
        if sys_idx not in sys_pm_buf:
            sys_pm_buf[sys_idx] = [[] for _ in range(n_parts)]
        for pi in range(n_parts):
            ent = decoded_map.get((pi, g_meas_num))
            if ent is not None:
                m_dec, toks, _mb = ent
                m = m_dec
                if _measure_ok_for_beats(m, toks, meas_beats):
                    v2_ok += 1
            else:
                m = m21stream.Measure(number=g_meas_num)
                r = m21note.Rest()
                r.duration.quarterLength = mdur
                m.insert(0.0, r)
            if pi == 0 and sys_idx > 0 and mi_local == 0:
                m.insert(0.0, m21layout.SystemLayout(isNew=True))
            # Strip decoded context elements and emit consistent header transitions
            for cls_rm in (m21clef.Clef, m21key.KeySignature, m21meter.TimeSignature):
                for old_el in list(m.getElementsByClass(cls_rm)):
                    m.remove(old_el)
            ct = ps_snap[pi]["clef"]
            ks = ps_snap[pi]["key_sharps"]
            if g_meas_num == 1 or ct != rendered_clef[pi]:
                m.insert(0.0, make_m21_clef(ct))
                rendered_clef[pi] = ct
            if g_meas_num == 1 or ks != rendered_ks[pi]:
                ks_obj = m21key.KeySignature(ks)
                cf = ps_snap[pi].get("cancel_fifths")
                if g_meas_num > 1 and cf is not None and int(cf) != 0:
                    ks_obj._delight_cancel_fifths = int(cf)
                m.insert(0.0, ks_obj)
                rendered_ks[pi] = ks
            if g_meas_num == 1 or sys_ts != rendered_ts[pi]:
                m.insert(0.0, m21meter.TimeSignature(f"{sys_ts[0]}/{sys_ts[1]}"))
                rendered_ts[pi] = sys_ts
            total_notes += len(list(m.flatten().notes))
            parts[pi].insert(global_beat, m)
            sys_pm_buf[sys_idx][pi].append(m)
        global_beat += mdur

    for sys_idx, pm_buf in sys_pm_buf.items():
        bm = sys_bar_meta.get(sys_idx)
        if bm is None:
            continue
        total_sp_bars += len(
            _apply_system_special_barlines(
                dark, bm["sys_st"], bm["kept_mx"], pm_buf, bm["sys_d"],
                bm["repeat_dots"], bm["sys_nh"],
                hdr_end_x_first=bm["hdr_end_x"],
                opening_repeat_override=bm["pop_open_rep"],
            )
        )

    sc = m21stream.Score()
    for p in parts:
        sc.insert(0, p)
    return sc, {
        "measures": len(layout_records),
        "notes": total_notes,
        "v2_beat_ok": v2_ok,
        "special_barlines": total_sp_bars,
        "final_state": {"part_state": part_state, "has_explicit_ts": True},
    }


def reconstruct_score_hybrid(
    gray: np.ndarray,
    dets: list[dict],
    v2_model: MeasureSeqNet,
    vocab: Vocab,
    device: torch.device,
    default_time_sig: tuple[int, int] = (4, 4),
    initial_state: dict | None = None,
    beam_size: int = 3,
    target_h: int = 128,
    max_w: int = 640,
    beam_polys: list[dict] | None = None,
    soft_beat_mode: bool = False,
    beat_gate: str = "strict",
) -> tuple[m21stream.Score, dict]:
    """Hybrid v1+v2 arbiter: replaces each measure where v2 satisfies beat gating."""
    sc_v1, diag_v1 = reconstruct_score(
        gray, dets, default_time_sig=default_time_sig, initial_state=initial_state,
        beam_polys=beam_polys, soft_beat_mode=soft_beat_mode,
    )
    ext = _extract_v2_measures(
        gray, dets, v2_model, vocab, device,
        default_time_sig=default_time_sig, initial_state=initial_state,
        beam_size=beam_size, target_h=target_h, max_w=max_w,
        measure_eff_beats=diag_v1.get("measure_eff_beats"),
    )
    if ext is None:
        return sc_v1, {**diag_v1, "hybrid_v2_used": 0, "hybrid_v1_kept": 0}
    _n_parts, _ps, _lrecs, decoded_map, has_mid_clef, _dark, _sbm = ext
    v2_used, v1_kept = 0, 0
    swapped_keys: set[tuple[int, int]] = set()
    # Skip v2 on C-clefs (CLEF:C0/C4/C6 = 0.18% of training corpus) and mid-measure clef switches!
    for pi, p in enumerate(sc_v1.parts):
        for m_v1 in p.getElementsByClass("Measure"):
            mn = int(m_v1.number)
            ent = decoded_map.get((pi, mn))
            if ent is None or (pi, mn) in has_mid_clef:
                v1_kept += 1
                continue
            m_v2, toks_v2, mb = ent
            clef_tok_m = toks_v2[1] if len(toks_v2) > 1 else "CLEF:G"
            has_notes = bool(list(m_v2.flatten().notesAndRests))
            if clef_tok_m.startswith("CLEF:C") or not _should_swap_measure(
                has_notes, _voice1_dur_sum(toks_v2), _measure_v1_dur(m_v1), mb, beat_gate=beat_gate,
            ):
                v1_kept += 1
                continue
            # Keep v1's headers, dynamics, hairpins, system layout; swap only notes/rests/voices!
            for old_el in list(m_v1.voices) + list(m_v1.notesAndRests):
                m_v1.remove(old_el)
            if list(m_v2.voices):
                for v in list(m_v2.voices):
                    m_v1.insert(0.0, v)
            else:
                for el in list(m_v2.notesAndRests):
                    m_v1.insert(el.offset, el)
            swapped_keys.add((pi, mn))
            v2_used += 1
    re_hps, re_slurs, re_pedals = reattach_expressions_after_swap(sc_v1, diag_v1, swapped_keys=swapped_keys)
    _normalize_score_accidentals(sc_v1)
    diag_out = dict(diag_v1)
    diag_out["hybrid_v2_used"] = v2_used
    diag_out["hybrid_v1_kept"] = v1_kept
    diag_out["hairpins"] = re_hps
    diag_out["slurs"] = re_slurs
    diag_out["pedals"] = re_pedals
    return sc_v1, diag_out
