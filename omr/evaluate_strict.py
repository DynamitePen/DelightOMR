"""omr.evaluate_strict — 严格多维度 MusicXML 评测器（Strict v2，双轨对照旧版锁定裁判）。

评测维度:
1. 严格音符 F1 (`strict_note_f1`): 音高精确 + 起拍误差 <= onset_tol + 时值误差 <= dur_tol (+ 可选声部精确);
2. 宽松音符 F1 (`relaxed_note_f1`): 仅音高 + 0.5 拍容差（对齐旧版锁定 omr/evaluate.py，方便横向对比）;
3. 骨架完整性: 谱号 / 调号 / 拍号 / 小节数准确率 + 小节拍数守恒率 (`beat_conservation_rate`);
4. 次级记号 F1: 休止符、力度记号、渐强渐弱 hairpin、演奏法 articulation、延音线 tie;
5. T0–T6 级联代价健康分 (`health_score` 0–100%, `t0_errors`, `t1_errors`, `cost_per_100_notes`) 与综合分。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from music21 import (
    clef as m21clef,
    converter,
    dynamics as m21dyn,
    key as m21key,
    meter as m21meter,
    note as m21note,
    stream as m21stream,
)

from omr.cost_model_v2 import score_symbol_errors


def _load_score(score_or_path):
    if isinstance(score_or_path, m21stream.Score):
        return score_or_path
    return converter.parse(str(score_or_path))


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) else (1.0 if fp == 0 else 0.0)
    f = 2.0 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def _extract_notes(score: m21stream.Score) -> list[dict]:
    """提取全谱音符列表: [{midi, onset, dur, voice, part, tie_start, artics}]。"""
    out = []
    for pi, part in enumerate(score.parts):
        flat = part.flatten()
        for el in flat.notes:
            if el.isRest:
                continue
            off = float(el.offset)
            ql = float(el.duration.quarterLength)
            if ql <= 0.0:
                continue
            vid = str(getattr(el.activeSite, "id", "1")) if isinstance(el.activeSite, m21stream.Voice) else "1"
            tie_s = bool(el.tie is not None and el.tie.type in ("start", "continue"))
            arts = [a.name for a in (el.articulations or []) if getattr(a, "name", None)]
            pitches = el.pitches if hasattr(el, "pitches") else [el.pitch]
            for p in pitches:
                out.append({
                    "midi": int(p.midi),
                    "onset": off,
                    "dur": ql,
                    "voice": vid,
                    "part": pi,
                    "tie_start": tie_s,
                    "artics": arts,
                })
    out.sort(key=lambda x: (x["onset"], x["midi"], x["part"], x["voice"]))
    return out


def _extract_rests(score: m21stream.Score) -> list[tuple[float, float]]:
    out = []
    for part in score.parts:
        for r in part.flatten().getElementsByClass(m21note.Rest):
            ql = float(r.duration.quarterLength)
            if ql > 0:
                out.append((float(r.offset), ql))
    out.sort()
    return out


def _extract_dynamics(score: m21stream.Score) -> list[tuple[float, str]]:
    out = []
    for d in score.flatten().getElementsByClass(m21dyn.Dynamic):
        val = (d.value or "").strip().lower()
        if val:
            out.append((float(d.offset), val))
    out.sort()
    return out


def _extract_hairpins(score: m21stream.Score) -> list[tuple[str, float, float]]:
    out = []
    flat = score.flatten()
    for w in flat.getElementsByClass("DynamicWedge"):
        kind = "cresc" if "Cresc" in w.__class__.__name__ else "dim"
        try:
            first = w.getFirst()
            last = w.getLast()
            s = float(first.getOffsetInHierarchy(score))
            e = float(last.getOffsetInHierarchy(score))
            if e < s:
                s, e = e, s
            out.append((kind, s, e))
        except Exception:
            continue
    out.sort()
    return out


def _extract_skeleton(score: m21stream.Score) -> dict:
    parts = list(score.parts)
    clefs = []
    keys = []
    ts_list = []
    n_measures = 0
    cons_ok = 0
    cons_tot = 0

    if parts:
        p0 = parts[0]
        ms = list(p0.getElementsByClass(m21stream.Measure))
        n_measures = len(ms)
        # 初始谱号/调号/拍号
        for p in parts:
            cl = next(iter(p.recurse().getElementsByClass(m21clef.Clef)), None)
            if cl is not None:
                clefs.append(cl.__class__.__name__)
            ks = next(iter(p.recurse().getElementsByClass(m21key.KeySignature)), None)
            if ks is not None:
                keys.append(int(ks.sharps))
        cur_ts = None
        for m in ms:
            ts_here = next(iter(m.getElementsByClass(m21meter.TimeSignature)), None)
            if ts_here is not None:
                cur_ts = ts_here
                ts_list.append(ts_here.ratioString)
            if cur_ts is None or (m.number is not None and m.number <= 1):
                continue
            declared = float(cur_ts.barDuration.quarterLength)
            if declared <= 0:
                continue
            # 检查主声部或无声部容器时值总和是否守恒
            voices = list(m.voices)
            if voices:
                v_durs = [float(v.highestTime) for v in voices if float(v.highestTime) > 0]
                if v_durs:
                    cons_tot += 1
                    if all(abs(vd - declared) <= 0.05 for vd in v_durs):
                        cons_ok += 1
            else:
                ht = float(m.highestTime)
                if ht > 0:
                    cons_tot += 1
                    if abs(ht - declared) <= 0.05:
                        cons_ok += 1

    return {
        "clefs": clefs,
        "keys": keys,
        "time_sigs": ts_list,
        "n_measures": n_measures,
        "beat_cons_ok": cons_ok,
        "beat_cons_tot": cons_tot,
        "beat_conservation_rate": round(cons_ok / cons_tot, 4) if cons_tot else 1.0,
    }


def _estimate_shift(t_notes: list[dict], h_notes: list[dict], max_shift: float = 4.0) -> float:
    """估计全局起拍偏移（仅在允许偏移时，以 0.25 拍网格找最多匹配）。"""
    if len(t_notes) < 5 or len(h_notes) < 5:
        return 0.0
    t_by_midi = defaultdict(list)
    for n in t_notes:
        t_by_midi[n["midi"]].append(n["onset"])
    votes: dict[float, int] = defaultdict(int)
    for hn in h_notes[:200]:
        for toff in t_by_midi.get(hn["midi"], ()):
            d = toff - hn["onset"]
            if abs(d) <= max_shift:
                k = round(d * 4.0) / 4.0
                votes[k] += 1
    if not votes:
        return 0.0
    best_k, best_v = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    return float(best_k) if best_v >= 3 else 0.0


def _match_notes(
    t_notes: list[dict],
    h_notes: list[dict],
    shift: float,
    onset_tol: float,
    dur_tol: float | None,
    voice_exact: bool = False,
) -> tuple[int, int, int, int]:
    """1-to-1 贪心精确匹配，返回 (tp, fp, fn, dur_mismatch_among_pitch_hits)。"""
    t_by_midi: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for idx, tn in enumerate(t_notes):
        t_by_midi[tn["midi"]].append((idx, tn))
    used = set()
    tp = 0
    dur_bad = 0
    for hn in h_notes:
        ho = hn["onset"] + shift
        best = None
        best_score = 1e9
        for idx, tn in t_by_midi.get(hn["midi"], ()):
            if idx in used:
                continue
            dt = abs(ho - tn["onset"])
            if dt > onset_tol:
                continue
            if voice_exact and hn["voice"] != tn["voice"]:
                continue
            dd = abs(hn["dur"] - tn["dur"])
            if dur_tol is not None and dd > dur_tol:
                if best is None:
                    best = (-1, dt, dd)
                continue
            sc = dt + 0.25 * dd
            if sc < best_score:
                best_score = sc
                best = (idx, dt, dd)
        if best is not None and best[0] >= 0:
            used.add(best[0])
            tp += 1
        elif best is not None and best[0] == -1:
            dur_bad += 1
    fp = len(h_notes) - tp
    fn = len(t_notes) - tp
    return tp, fp, fn, dur_bad


def evaluate_musicxml_strict(
    truth_score_or_path,
    hyp_score_or_path,
    onset_tol: float = 0.05,
    dur_tol: float | None = 0.02,
    voice_exact: bool = False,
    allow_shift: bool = True,
) -> dict:
    """严格多维度评测真值 vs 预测 MusicXML。"""
    t_sc = _load_score(truth_score_or_path)
    h_sc = _load_score(hyp_score_or_path)

    t_notes = _extract_notes(t_sc)
    h_notes = _extract_notes(h_sc)
    shift = _estimate_shift(t_notes, h_notes) if allow_shift else 0.0

    # 1. 严格音符匹配 vs 宽松音符匹配 vs 纯音高匹配
    s_tp, s_fp, s_fn, s_dur_bad = _match_notes(t_notes, h_notes, shift, onset_tol, dur_tol, voice_exact)
    sp, sr, sf = _f1(s_tp, s_fp, s_fn)
    p_tp, p_fp, p_fn, _ = _match_notes(t_notes, h_notes, shift, onset_tol, None, False)
    _pp, _pr, pf = _f1(p_tp, p_fp, p_fn)
    r_tp, r_fp, r_fn, _ = _match_notes(t_notes, h_notes, shift, 0.5, None, False)
    _rp, _rr, rf = _f1(r_tp, r_fp, r_fn)
    dur_exact_rate = round(s_tp / p_tp, 4) if p_tp else (1.0 if not t_notes else 0.0)

    # 2. 骨架完整性
    t_sk = _extract_skeleton(t_sc)
    h_sk = _extract_skeleton(h_sc)
    clef_ok = (t_sk["clefs"] == h_sk["clefs"]) if t_sk["clefs"] else True
    key_ok = (t_sk["keys"] == h_sk["keys"]) if t_sk["keys"] else True
    ts_ok = (t_sk["time_sigs"][:1] == h_sk["time_sigs"][:1]) if t_sk["time_sigs"] else True
    meas_diff = abs(t_sk["n_measures"] - h_sk["n_measures"])
    meas_acc = round(max(0.0, 1.0 - meas_diff / max(t_sk["n_measures"], 1)), 4) if t_sk["n_measures"] else 1.0
    skeleton_score = round(
        0.25 * float(clef_ok)
        + 0.25 * float(key_ok)
        + 0.20 * float(ts_ok)
        + 0.15 * meas_acc
        + 0.15 * h_sk["beat_conservation_rate"],
        4,
    )

    # 3. 休止符 / 力度 / hairpin / 演奏法 / 延音线
    t_rests, h_rests = _extract_rests(t_sc), _extract_rests(h_sc)
    used_r = set()
    r_hit = 0
    for ho, hd in h_rests:
        ho_s = ho + shift
        for idx, (to, td) in enumerate(t_rests):
            if idx not in used_r and abs(ho_s - to) <= 0.1 and abs(hd - td) <= 0.05:
                used_r.add(idx)
                r_hit += 1
                break
    rest_p, rest_r, rest_f = _f1(r_hit, len(h_rests) - r_hit, len(t_rests) - r_hit)

    t_dyns, h_dyns = _extract_dynamics(t_sc), _extract_dynamics(h_sc)
    used_d = set()
    d_hit = 0
    for ho, hv in h_dyns:
        ho_s = ho + shift
        for idx, (to, tv) in enumerate(t_dyns):
            if idx not in used_d and hv == tv and abs(ho_s - to) <= 0.5:
                used_d.add(idx)
                d_hit += 1
                break
    dyn_p, dyn_r, dyn_f = _f1(d_hit, len(h_dyns) - d_hit, len(t_dyns) - d_hit)

    t_hps, h_hps = _extract_hairpins(t_sc), _extract_hairpins(h_sc)
    used_h = set()
    h_hit = 0
    for hk, hs, he in h_hps:
        hs_s, he_s = hs + shift, he + shift
        for idx, (tk, ts, te) in enumerate(t_hps):
            if idx in used_h or tk != hk:
                continue
            ov = max(0.0, min(he_s, te) - max(hs_s, ts))
            un = max(he_s, te) - min(hs_s, ts)
            if un > 0 and ov / un >= 0.3:
                used_h.add(idx)
                h_hit += 1
                break
    hp_p, hp_r, hp_f = _f1(h_hit, len(h_hps) - h_hit, len(t_hps) - h_hit)

    t_art = [(n["onset"], a) for n in t_notes for a in n["artics"]]
    h_art = [(n["onset"], a) for n in h_notes for a in n["artics"]]
    used_a = set()
    a_hit = 0
    for ho, ha in h_art:
        ho_s = ho + shift
        for idx, (to, ta) in enumerate(t_art):
            if idx not in used_a and ha == ta and abs(ho_s - to) <= 0.1:
                used_a.add(idx)
                a_hit += 1
                break
    art_p, art_r, art_f = _f1(a_hit, len(h_art) - a_hit, len(t_art) - a_hit)

    t_ties = [(n["midi"], n["onset"]) for n in t_notes if n["tie_start"]]
    h_ties = [(n["midi"], n["onset"]) for n in h_notes if n["tie_start"]]
    used_ti = set()
    ti_hit = 0
    for hm, ho in h_ties:
        ho_s = ho + shift
        for idx, (tm, to) in enumerate(t_ties):
            if idx not in used_ti and hm == tm and abs(ho_s - to) <= 0.1:
                used_ti.add(idx)
                ti_hit += 1
                break
    tie_p, tie_r, tie_f = _f1(ti_hit, len(h_ties) - ti_hit, len(t_ties) - ti_hit)

    # 表现综合分（仅在真值存在的维度上平均）
    expr_parts = []
    if t_dyns:
        expr_parts.append(dyn_f)
    if t_hps:
        expr_parts.append(hp_f)
    if t_art:
        expr_parts.append(art_f)
    if t_ties:
        expr_parts.append(tie_f)
    expr_score = round(sum(expr_parts) / len(expr_parts), 4) if expr_parts else 1.0

    # 4. 喂入 T0–T6 级联代价模型
    t_counts = {
        "clef": max(len(t_sk["clefs"]), 1),
        "keySharp": max(len(t_sk["keys"]), 1),
        "timeSig4": max(len(t_sk["time_sigs"]), 1),
        "barline": max(t_sk["n_measures"], 1),
        "noteheadBlack": len(t_notes),
        "restQuarter": len(t_rests),
        "dynamicP": len(t_dyns),
        "hairpin": len(t_hps),
        "articStaccato": len(t_art),
        "tie": len(t_ties),
    }
    err_map = {
        "clef": (0, 0) if clef_ok else (0, 0),
        "keySharp": (0, 0) if key_ok else (0, 0),
        "timeSig4": (0, 0) if ts_ok else (0, 0),
        "barline": (max(0, t_sk["n_measures"] - h_sk["n_measures"]), max(0, h_sk["n_measures"] - t_sk["n_measures"])),
        "noteheadBlack": (s_fn, s_fp),
        "restQuarter": (len(t_rests) - r_hit, len(h_rests) - r_hit),
        "dynamicP": (len(t_dyns) - d_hit, len(h_dyns) - d_hit),
        "hairpin": (len(t_hps) - h_hit, len(h_hps) - h_hit),
        "articStaccato": (len(t_art) - a_hit, len(h_art) - a_hit),
        "tie": (len(t_ties) - ti_hit, len(h_ties) - ti_hit),
    }
    val_map = {}
    if not clef_ok:
        val_map["clef"] = max(1, len(t_sk["clefs"]))
    if not key_ok:
        val_map["keySharp"] = max(1, len(t_sk["keys"]))
    if not ts_ok:
        val_map["timeSig4"] = 1

    cost_res = score_symbol_errors(t_counts, err_map, val_map, n_notes=len(t_notes))
    composite = round(
        0.50 * sf
        + 0.20 * skeleton_score
        + 0.15 * expr_score
        + 0.15 * (cost_res["health_score"] / 100.0),
        4,
    )

    return {
        "shift_beats": round(shift, 3),
        "notes_truth": len(t_notes),
        "notes_hyp": len(h_notes),
        "strict_note_p": sp,
        "strict_note_r": sr,
        "strict_note_f1": sf,
        "pitch_only_f1": pf,
        "relaxed_note_f1": rf,
        "dur_exact_rate": dur_exact_rate,
        "dur_mismatch_count": s_dur_bad,
        "clef_exact": clef_ok,
        "key_exact": key_ok,
        "time_sig_exact": ts_ok,
        "measures_truth": t_sk["n_measures"],
        "measures_hyp": h_sk["n_measures"],
        "measure_count_acc": meas_acc,
        "beat_conservation_rate": h_sk["beat_conservation_rate"],
        "skeleton_score": skeleton_score,
        "rest_f1": rest_f,
        "rest_truth": len(t_rests),
        "dyn_f1": dyn_f,
        "dyn_truth": len(t_dyns),
        "hairpin_f1": hp_f,
        "hairpin_truth": len(t_hps),
        "artic_f1": art_f,
        "artic_truth": len(t_art),
        "tie_f1": tie_f,
        "tie_truth": len(t_ties),
        "expression_score": expr_score,
        "health_score": cost_res["health_score"],
        "cost_per_100_notes": cost_res["cost_per_100_notes"],
        "total_cost": cost_res["total_cost"],
        "t0_errors": cost_res["t0_errors"],
        "t1_errors": cost_res["t1_errors"],
        "t0_t1_catastrophic": cost_res["t0_t1_catastrophic"],
        "tier_errors": cost_res["tier_errors"],
        "strict_composite": composite,
    }
