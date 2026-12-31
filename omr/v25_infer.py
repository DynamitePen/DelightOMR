"""omr.v25_infer — DelightOMR v2.5 大谱表左右手联合整页推理与混合仲裁器。

核心特点:
- 对每个 2 谱表钢琴大谱表系统 (RH+LH)，将同一小节的上下两行裁图等宽对齐纵向拼接为 `(1, 256, W)`，
  送入 `GrandMeasureSeqNet` 同步联合解码左右手；
- 严格保留 `v1` 的高精度谱首(谱号/调号/拍号)、特殊小节线、踏板、渐强/渐弱、端点级连音线及可选 `Beam-OBB` 符杠；
- 支持 `beam_size=1`（贪心，EP18 未见集 `JOINT=0.9349`）与 `beam_size=3`（双手拍数联合守恒奖励）按需切换对比。
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from music21 import stream as m21stream

from omr.reconstruct import (
    PITCH_CLEFS,
    _assign_symbols_to_staves,
    _binarize_dark,
    _detect_key_signature_change,
    _detect_trailing_cautionary_key_change,
    _norm_det,
    _normalize_score_accidentals,
    _parse_timesig_digits,
    detect_barlines_geom,
    detect_staff_lines_subpixel,
    group_systems_and_parts,
    make_clef_tuple,
    reattach_expressions_after_swap,
    reconstruct_score,
    segment_measures,
)
from omr.v2_infer import (
    _clef_tuple_to_tok,
    _decode_crop_batch,
    _measure_v1_dur,
    _should_swap_measure,
)
from omr.v2_model import _voice1_dur_sum
from omr.v2_tokenizer import Vocab, decode_measure
from omr.v25_grand import (
    GRAND_PROMPT_LEN,
    GrandMeasureSeqNet,
    decode_grand_measure,
    grand_beat_sums,
    split_grand_tokens,
)
from omr.v3_next2d import (
    GrandNext2DNet,
    decode_v3_measure,
    make_2d_mem_pad_mask,
    v3_beat_sums,
)


def load_v25_bundle(
    ckpt_path: str | Path,
    vocab_path: str | Path | None = None,
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    arch = str(ck.get("arch", "v25_grand"))
    if vocab_path is None:
        from omr.paths import DATA_ROOT
        vocab_path = ck.get("vocab_path") or (
            str(DATA_ROOT / "delightomr_v3_next2d/vocab.json")
            if arch == "v3_next2d"
            else str(DATA_ROOT / "delightomr_v25_grand/vocab.json")
        )
    vocab = Vocab.load(vocab_path)
    if arch == "v3_next2d":
        model = GrandNext2DNet(
            vocab_size=int(ck.get("vocab_size", len(vocab))),
            pad_id=int(ck.get("pad_id", vocab.pad_id)),
            d_model=int(ck.get("d_model", 384)),
            nhead=8,
            num_decoder_layers=int(ck.get("layers", 6)),
            dim_ff=int(ck.get("d_model", 384)) * 4,
            dropout=0.0,
            max_h_feat=int(ck.get("max_h_feat", 32)),
            max_w_feat=int(ck.get("max_w_feat", 64)),
            max_seq_len=int(ck.get("max_seq_len", 512)),
        ).to(device)
        model.input_polarity = str(ck.get("input_polarity", "white_one"))
    else:
        model = GrandMeasureSeqNet(
            vocab_size=int(ck.get("vocab_size", len(vocab))),
            pad_id=int(ck.get("pad_id", vocab.pad_id)),
            d_model=int(ck.get("d_model", 384)),
            nhead=8,
            num_decoder_layers=int(ck.get("layers", 6)),
            dim_ff=int(ck.get("d_model", 384)) * 4,
            dropout=0.0,
            horiz_stride=int(ck.get("horiz_stride", 4)),
        ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, vocab, device


def _decode_grand_batch(
    crops_info: list[tuple[np.ndarray, str, str, int, str, float]],
    model: GrandMeasureSeqNet | GrandNext2DNet,
    vocab: Vocab,
    device: torch.device,
    beam_size: int = 1,
    max_len: int | None = None,
    batch_size: int = 16,
    beat_bonus: tuple[float, float, float] = (1.2, 1.2, 0.6),
) -> list[list[str]]:
    is_v3 = getattr(model, "arch", "v25_grand") == "v3_next2d"
    hs = int(model.horiz_stride)
    eff_max_len = int(max_len) if max_len is not None else (280 if is_v3 else 240)
    all_toks: list[list[str]] = []
    for start in range(0, len(crops_info), batch_size):
        chunk = crops_info[start : start + batch_size]
        max_w_raw = max(c[0].shape[1] for c in chunk)
        max_w = int(math.ceil(max_w_raw / float(hs)) * hs)
        B = len(chunk)
        if is_v3:
            imgs = torch.ones((B, 1, 256, max_w), dtype=torch.float32, device=device)
            valid_widths: list[int] = []
        else:
            imgs = torch.zeros((B, 1, 256, max_w), dtype=torch.float32, device=device)
            t_mem = max_w // hs
            mem_pad = torch.ones((B, t_mem), dtype=torch.bool, device=device)
        prompts = []
        ts_list = []
        for i, (im, cr, cl, key_k, ts_s, ts_b) in enumerate(chunk):
            w = im.shape[1]
            if is_v3:
                imgs[i, 0, :, :w] = torch.from_numpy(im.astype(np.float32) / 255.0)
                valid_widths.append(w)
            else:
                imgs[i, 0, :, :w] = torch.from_numpy(1.0 - im.astype(np.float32) / 255.0)
                valid_t = max(1, int(math.ceil(w / float(hs))))
                mem_pad[i, : min(t_mem, valid_t)] = False
            prompts.append([
                vocab.bos_id,
                vocab.stoi.get(cr, vocab.unk_id),
                vocab.stoi.get(cl, vocab.unk_id),
                vocab.stoi.get(f"KEY:{max(-7, min(7, int(key_k)))}", vocab.unk_id),
                vocab.stoi.get(f"TS:{ts_s}", vocab.unk_id),
            ])
            ts_list.append(ts_b)
        if is_v3:
            mem_pad = make_2d_mem_pad_mask(valid_widths, h_e=256 // hs, w_e=max_w // hs, stride=hs, device=device)
        prompt_t = torch.tensor(prompts, dtype=torch.long, device=device)
        if beam_size > 1:
            gen_ids = model.generate_beam_grand(
                imgs, prompt_t, vocab, ts_beats=ts_list,
                beam_size=beam_size, max_len=eff_max_len, eos_id=vocab.eos_id,
                mem_pad_mask=mem_pad, beat_bonus=beat_bonus,
            )
        else:
            gen_ids = model.generate(
                imgs, prompt_t, max_len=eff_max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
            ).cpu().tolist()
        for seq_ids in gen_ids:
            all_toks.append(vocab.decode(seq_ids, stop_at_eos=True))
    return all_toks


def _swap_measure_notes(m_dst: m21stream.Measure, m_src: m21stream.Measure) -> None:
    for old_el in list(m_dst.voices) + list(m_dst.notesAndRests):
        m_dst.remove(old_el)
    if list(m_src.voices):
        for v in list(m_src.voices):
            m_dst.insert(0.0, v)
    else:
        for el in list(m_src.notesAndRests):
            m_dst.insert(el.offset, el)


def _v25_dropped_beamed_run(
    m_dec: m21stream.Measure,
    m_v1: m21stream.Measure,
    mx1: float,
    mx2: float,
    st_geom: dict,
    beam_polys: list[dict] | None,
    local_stems: list[tuple[float, float, float]] | None,
) -> bool:
    """Veto v2.5 measure replacement when Beam-OBB sees a dense beamed run that v2.5 dropped."""
    if not beam_polys or m_dec is None or m_v1 is None:
        return False
    from omr.beam_obb import (
        _cluster_stem_anchors,
        _max_beam_levels_for_duration,
        _merge_collinear_beams,
        _stem_beam_signature,
    )

    d = max(4.0, float(st_geom["d_staff"]))
    yt, yb = float(st_geom["y_top"]), float(st_geom["y_bottom"])
    local_polys = [
        b for b in beam_polys
        if float(b["x2"]) >= mx1 - 0.5 * d and float(b["x1"]) <= mx2 + 0.5 * d
        and max(float(b["y1"]), float(b["y2"])) >= yt - 5.0 * d
        and min(float(b["y1"]), float(b["y2"])) <= yb + 5.0 * d
    ]
    if not local_polys:
        return False
    local_polys = _merge_collinear_beams(local_polys, d)
    anchors = _cluster_stem_anchors(local_stems, mx1, mx2, yt, yb, d)
    if not anchors:
        return False

    n_obb_fast = 0
    n_obb_beamed = 0
    for sx, sy1, sy2 in anchors:
        obs_full, _obs_tot, _sdir = _stem_beam_signature(sx, sy1, sy2, local_polys, d)
        if obs_full >= 2:
            n_obb_fast += 1
        if obs_full >= 1:
            n_obb_beamed += 1

    def _count_meas_notes(m_obj: m21stream.Measure) -> tuple[int, int]:
        n_fast = 0
        n_subq = 0
        for el in m_obj.flatten().notes:
            dur = getattr(el, "duration", None)
            if dur is None or dur.isGrace:
                continue
            lv = _max_beam_levels_for_duration(dur)
            if lv >= 2:
                n_fast += 1
            if lv >= 1:
                n_subq += 1
        return n_fast, n_subq

    v25_fast, v25_subq = _count_meas_notes(m_dec)
    v1_fast, v1_subq = _count_meas_notes(m_v1)

    if n_obb_fast >= 4 and v25_fast <= max(1, int(0.35 * n_obb_fast)) and v1_fast >= max(3, v25_fast + 3):
        return True
    if n_obb_beamed >= 6 and v25_subq <= int(0.45 * n_obb_beamed) and v1_subq >= max(5, v25_subq + 4):
        return True
    return False


def reconstruct_score_v25_hybrid(
    gray: np.ndarray,
    dets: list[dict],
    v25_model: GrandMeasureSeqNet,
    v25_vocab: Vocab,
    device: torch.device,
    default_time_sig: tuple[int, int] = (4, 4),
    initial_state: dict | None = None,
    beam_size: int = 1,
    max_w: int = 640,
    beam_polys: list[dict] | None = None,
    require_both_hands: bool = False,
    v2_model=None,
    v2_vocab: Vocab | None = None,
    beat_bonus: tuple[float, float, float] = (0.3, 0.3, 0.15),
    soft_beat_mode: bool = False,
    beat_gate: str = "strict",
) -> tuple[m21stream.Score, dict]:
    """Hybrid v1 + v2.5 Grand-Staff RH+LH arbiter with optional v2 single-staff fallback."""
    sc_v1, diag_v1 = reconstruct_score(
        gray, dets, default_time_sig=default_time_sig, initial_state=initial_state,
        beam_polys=beam_polys, soft_beat_mode=soft_beat_mode,
    )
    measure_eff_beats = diag_v1.get("measure_eff_beats") or {}
    norm_dets = [_norm_det(d) for d in dets]
    staff_raw = [d for d in norm_dets if d["cls"] == "staff"]
    if not staff_raw:
        return sc_v1, {**diag_v1, "hybrid_v25_used": 0, "hybrid_v2_fallback_used": 0, "hybrid_v1_kept": 0}

    dark = _binarize_dark(gray) if gray is not None and gray.size > 0 else None
    staves = [detect_staff_lines_subpixel(gray, sb) for sb in staff_raw]
    barlines = [d for d in norm_dets if d["cls"] == "barline"]
    braces = [d for d in norm_dets if d["cls"] == "brace"]
    systems, _ = group_systems_and_parts(staves, braces, barlines, dark=dark)
    if not systems:
        return sc_v1, {**diag_v1, "hybrid_v25_used": 0, "hybrid_v2_fallback_used": 0, "hybrid_v1_kept": 0}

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
    staff_dets_by_sys, _st, _bm, _fl, _ex = _assign_symbols_to_staves(systems, sym_pool, dark)

    H, W = gray.shape
    crops_info = []
    crop_meta = []  # (g_meas_num, rh_pi, lh_pi, clef_r_tok, clef_l_tok, target_beats)
    crop_geom = []  # (mx1, mx2, st_r, st_l, sys_stems)
    fb_crops_info = []
    fb_crop_meta = []  # (g_meas_num, si, clef_tok, target_beats)
    has_mid_clef: set[tuple[int, int]] = set()
    score_meas_idx = 0

    for sys_idx, sys_st in enumerate(systems):
        sys_d = float(np.median([s["d_staff"] for s in sys_st]))
        sy1_b = min(s["y_top"] for s in sys_st)
        sy2_b = max(s["y_bottom"] for s in sys_st)
        bar_y1, bar_y2 = sy1_b - 2.0 * sys_d, sy2_b + 2.0 * sys_d
        staff_dets = staff_dets_by_sys[sys_idx]
        sys_stems = [(float(x["cx"]), float(x["y1"]), float(x["y2"])) for sl in staff_dets for x in sl if x["cls"] == "stem"]
        sys_nh = [x for sl in staff_dets for x in sl if x["cls"].startswith("notehead")]
        sys_hdr = [x for sl in staff_dets for x in sl if x["cls"].startswith(("clef", "key", "timeSig"))]
        geom_bars = detect_barlines_geom(gray, sys_st, sys_nh, sys_hdr, dark=dark)
        yolo_bars = [b for b in barlines if b.get("conf", 1.0) >= 0.45 and b["y2"] >= bar_y1 and b["y1"] <= bar_y2]
        measures_x = segment_measures(sys_st, geom_bars + yolo_bars)
        if not measures_x:
            continue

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

        kept_in_sys = 0
        sys_kept_mx: list[tuple[float, float]] = []
        for mi_local, (mx1, mx2) in enumerate(measures_x):
            if (mx2 - mx1) < 5.0 * sys_d:
                has_ev = any(
                    mx1 <= x["cx"] < mx2 and (x["cls"].startswith("notehead") or x["cls"].startswith("rest"))
                    for si in range(len(sys_st))
                    for x in staff_dets[si]
                )
                if not has_ev:
                    if sys_kept_mx:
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
            sys_kept_mx.append((mx1, mx2))
            kept_in_sys += 1
            g_meas_num = score_meas_idx + kept_in_sys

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
            if g_meas_num in measure_eff_beats:
                eb = float(measure_eff_beats[g_meas_num])
                if 0.25 <= eb < meas_beats - 0.05:
                    target_beats = eb

            if len(sys_st) == 2 and part_state[0]["key_sharps"] == part_state[1]["key_sharps"]:
                st_r, st_l = sys_st[0], sys_st[1]
                d_r, d_l = st_r["d_staff"], st_l["d_staff"]
                pad_x = 0.45 * max(d_r, d_l)
                cx1 = max(0, int(round(mx1 - pad_x)))
                cx2 = min(W, int(round(mx2 + pad_x)))
                ry1, ry2 = max(0, int(round(st_r["y_top"] - 2.0 * d_r))), min(H, int(round(st_r["y_bottom"] + 2.0 * d_r)))
                ly1, ly2 = max(0, int(round(st_l["y_top"] - 2.0 * d_l))), min(H, int(round(st_l["y_bottom"] + 2.0 * d_l)))
                cw = cx2 - cx1
                rh_h, lh_h = ry2 - ry1, ly2 - ly1
                if cw >= 32 and rh_h >= 24 and lh_h >= 24:
                    wr = max(16, int(round(cw * (128.0 / float(rh_h)))))
                    wl = max(16, int(round(cw * (128.0 / float(lh_h)))))
                    w_shared = max(wr, wl)
                    if w_shared <= max_w:
                        im_r = cv2.resize(gray[ry1:ry2, cx1:cx2], (w_shared, 128), interpolation=cv2.INTER_AREA)
                        im_l = cv2.resize(gray[ly1:ly2, cx1:cx2], (w_shared, 128), interpolation=cv2.INTER_AREA)
                        stacked = np.vstack([im_r, im_l])
                        cr = _clef_tuple_to_tok(part_state[0]["clef"])
                        cl = _clef_tuple_to_tok(part_state[1]["clef"])
                        ks_v = int(part_state[0]["key_sharps"])
                        crops_info.append((stacked, cr, cl, ks_v, f"{num}/{den}", target_beats))
                        crop_meta.append((g_meas_num, 0, 1, cr, cl, target_beats))
                        crop_geom.append((float(mx1), float(mx2), st_r, st_l, sys_stems))
            elif v2_model is not None and v2_vocab is not None:
                for si, st in enumerate(sys_st):
                    d_s = st["d_staff"]
                    pad_x = 0.45 * d_s
                    pad_y = 2.0 * d_s
                    cx1 = max(0, int(round(mx1 - pad_x)))
                    cx2 = min(W, int(round(mx2 + pad_x)))
                    cy1 = max(0, int(round(st["y_top"] - pad_y)))
                    cy2 = min(H, int(round(st["y_bottom"] + pad_y)))
                    cw, ch = cx2 - cx1, cy2 - cy1
                    if cw < 32 or ch < 24:
                        continue
                    new_w = max(16, int(round(cw * (128.0 / float(ch)))))
                    if new_w > max_w:
                        continue
                    crop = cv2.resize(gray[cy1:cy2, cx1:cx2], (new_w, 128), interpolation=cv2.INTER_AREA)
                    c_tok = _clef_tuple_to_tok(part_state[si]["clef"])
                    ks_v = int(part_state[si]["key_sharps"])
                    fb_crops_info.append((crop, c_tok, ks_v, f"{num}/{den}", target_beats))
                    fb_crop_meta.append((g_meas_num, si, c_tok, target_beats))

            for si, st in enumerate(sys_st):
                if cl_in_bar_by_staff[si]:
                    part_state[si]["clef"] = make_clef_tuple(cl_in_bar_by_staff[si][-1], st)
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
        score_meas_idx += kept_in_sys

    v25_used, v2_fb_used, v1_kept = 0, 0, 0
    swapped_keys: set[tuple[int, int]] = set()
    parts_list = list(sc_v1.parts)
    if crops_info and len(parts_list) >= 2:
        is_v3_model = getattr(v25_model, "arch", "v25_grand") == "v3_next2d"
        _beat_fn = v3_beat_sums if is_v3_model else grand_beat_sums
        _dec_fn = decode_v3_measure if is_v3_model else decode_grand_measure
        all_toks = _decode_grand_batch(
            crops_info, v25_model, v25_vocab, device, beam_size=beam_size, beat_bonus=beat_bonus,
        )
        p_rh_ms = {int(m.number): m for m in parts_list[0].getElementsByClass("Measure")}
        p_lh_ms = {int(m.number): m for m in parts_list[1].getElementsByClass("Measure")}
        for (mn, rh_pi, lh_pi, cr, cl, tb), (g_mx1, g_mx2, g_str, g_stl, g_stems), toks in zip(crop_meta, crop_geom, all_toks):
            if cr.startswith("CLEF:C") or cl.startswith("CLEF:C"):
                v1_kept += 2
                continue
            if (rh_pi, mn) in has_mid_clef or (lh_pi, mn) in has_mid_clef:
                v1_kept += 2
                continue
            m_v1_r = p_rh_ms.get(mn)
            m_v1_l = p_lh_ms.get(mn)
            if m_v1_r is None or m_v1_l is None:
                continue
            d_rh, d_lh = _beat_fn(toks)
            m_rh_dec, m_lh_dec = _dec_fn(toks, measure_number=mn)
            ok_rh = _should_swap_measure(
                bool(list(m_rh_dec.flatten().notesAndRests)), d_rh, _measure_v1_dur(m_v1_r), tb, beat_gate=beat_gate,
            )
            ok_lh = _should_swap_measure(
                bool(list(m_lh_dec.flatten().notesAndRests)), d_lh, _measure_v1_dur(m_v1_l), tb, beat_gate=beat_gate,
            )
            if ok_rh and _v25_dropped_beamed_run(m_rh_dec, m_v1_r, g_mx1, g_mx2, g_str, beam_polys, g_stems):
                ok_rh = False
            if ok_lh and _v25_dropped_beamed_run(m_lh_dec, m_v1_l, g_mx1, g_mx2, g_stl, beam_polys, g_stems):
                ok_lh = False
            if require_both_hands:
                if ok_rh and ok_lh:
                    _swap_measure_notes(m_v1_r, m_rh_dec)
                    _swap_measure_notes(m_v1_l, m_lh_dec)
                    swapped_keys.add((0, mn))
                    swapped_keys.add((1, mn))
                    v25_used += 2
                else:
                    v1_kept += 2
            else:
                if ok_rh:
                    _swap_measure_notes(m_v1_r, m_rh_dec)
                    swapped_keys.add((0, mn))
                    v25_used += 1
                else:
                    v1_kept += 1
                if ok_lh:
                    _swap_measure_notes(m_v1_l, m_lh_dec)
                    swapped_keys.add((1, mn))
                    v25_used += 1
                else:
                    v1_kept += 1

    if fb_crops_info and v2_model is not None and v2_vocab is not None:
        fb_toks_all = _decode_crop_batch(fb_crops_info, v2_model, v2_vocab, device, beam_size=beam_size)
        part_ms_maps = [{int(m.number): m for m in p.getElementsByClass("Measure")} for p in parts_list]
        for (mn, si, c_tok, tb), toks in zip(fb_crop_meta, fb_toks_all):
            if si >= len(part_ms_maps):
                continue
            if c_tok.startswith("CLEF:C") or (si, mn) in has_mid_clef:
                v1_kept += 1
                continue
            m_v1 = part_ms_maps[si].get(mn)
            if m_v1 is None:
                continue
            m_dec = decode_measure(toks, measure_number=mn)
            ok_fb = _should_swap_measure(
                bool(list(m_dec.flatten().notesAndRests)), _voice1_dur_sum(toks), _measure_v1_dur(m_v1), tb,
                beat_gate=beat_gate,
            )
            if ok_fb:
                _swap_measure_notes(m_v1, m_dec)
                swapped_keys.add((si, mn))
                v2_fb_used += 1
            else:
                v1_kept += 1

    re_hps, re_slurs, re_pedals = reattach_expressions_after_swap(sc_v1, diag_v1, swapped_keys=swapped_keys)
    _normalize_score_accidentals(sc_v1)
    diag_out = dict(diag_v1)
    diag_out["hybrid_v25_used"] = v25_used
    diag_out["hybrid_v2_fallback_used"] = v2_fb_used
    diag_out["hybrid_v1_kept"] = v1_kept
    diag_out["hairpins"] = re_hps
    diag_out["slurs"] = re_slurs
    diag_out["pedals"] = re_pedals
    return sc_v1, diag_out
