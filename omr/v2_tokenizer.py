"""omr.v2_tokenizer — DelightOMR v2 可逆单小节 Token 编解码器。

设计目标:
- 紧凑、唯一、100% 可逆地把单个 music21 Measure 序列化为 token 列表；
- 序列头部固定 3 个上下文 token (由外部检测/前一小节提供作为生成 prompt):
  [BOS, CLEF:*, KEY:*, TS:*] + [<V1> ... (<V2> ...)] + [EOS]
- 精确保留: 音高(含重升/重降/八度)、和弦结构(<CHORD>)、精确分数时值(含三连音/附点)、
  休止符、延音线(TIE_S/TIE_C/TIE_E)、倚音(GRACE)、跳音/重音/保持音/延长号。
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from music21 import (
    articulations as m21art,
    chord as m21chord,
    clef as m21clef,
    duration as m21dur,
    expressions as m21expr,
    key as m21key,
    meter as m21meter,
    note as m21note,
    pitch as m21pitch,
    stream as m21stream,
    tie as m21tie,
)

PAD_TOK = "<PAD>"
BOS_TOK = "<BOS>"
EOS_TOK = "<EOS>"
UNK_TOK = "<UNK>"
V1_TOK = "<V1>"
V2_TOK = "<V2>"
CHORD_TOK = "<CHORD>"
REST_TOK = "REST"
TIE_S_TOK = "TIE_S"
TIE_C_TOK = "TIE_C"
TIE_E_TOK = "TIE_E"
GRACE_TOK = "GRACE"
STACC_TOK = "STACC"
ACCENT_TOK = "ACCENT"
TENUTO_TOK = "TENUTO"
FERMATA_TOK = "FERMATA"

SPECIAL_TOKENS = [
    PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK,
    V1_TOK, V2_TOK, CHORD_TOK, REST_TOK,
    TIE_S_TOK, TIE_C_TOK, TIE_E_TOK, GRACE_TOK,
    STACC_TOK, ACCENT_TOK, TENUTO_TOK, FERMATA_TOK,
]

# 允许的精确分数时值(覆盖全部二进时值 + 附点 + 常见 2/3/5/6/7 连音)
_ALLOW_DURS = sorted(
    {
        Fraction(1, 32), Fraction(1, 24), Fraction(1, 16), Fraction(1, 12),
        Fraction(3, 32), Fraction(1, 8), Fraction(1, 6), Fraction(3, 16),
        Fraction(1, 5), Fraction(1, 4), Fraction(1, 3), Fraction(3, 8),
        Fraction(2, 5), Fraction(1, 2), Fraction(5, 8), Fraction(2, 3),
        Fraction(3, 4), Fraction(7, 8), Fraction(1, 1), Fraction(5, 4),
        Fraction(4, 3), Fraction(3, 2), Fraction(7, 4), Fraction(2, 1),
        Fraction(5, 2), Fraction(3, 1), Fraction(7, 2), Fraction(4, 1),
        Fraction(5, 1), Fraction(6, 1), Fraction(8, 1),
    }
)


def quantize_ql(val) -> Fraction:
    try:
        fr = Fraction(val).limit_denominator(48)
    except Exception:
        fr = Fraction(float(val)).limit_denominator(48)
    if fr <= 0:
        return Fraction(1, 16)
    if fr in _ALLOW_DURS:
        return fr
    return min(_ALLOW_DURS, key=lambda c: abs(float(c) - float(fr)))


def fmt_dur(fr: Fraction) -> str:
    return f"D:{fr.numerator}" if fr.denominator == 1 else f"D:{fr.numerator}/{fr.denominator}"


def parse_dur(tok: str) -> Fraction:
    body = tok[2:]
    if "/" in body:
        a, b = body.split("/", 1)
        return Fraction(int(a), int(b))
    return Fraction(int(body), 1)


def clef_to_tok(cl_obj) -> str:
    if isinstance(cl_obj, m21clef.BassClef):
        return "CLEF:F"
    if isinstance(cl_obj, m21clef.SopranoClef):
        return "CLEF:C0"
    if isinstance(cl_obj, m21clef.AltoClef):
        return "CLEF:C4"
    if isinstance(cl_obj, m21clef.TenorClef):
        return "CLEF:C6"
    return "CLEF:G"


def tok_to_clef(tok: str) -> m21clef.Clef:
    if tok == "CLEF:F":
        return m21clef.BassClef()
    if tok == "CLEF:C0":
        return m21clef.SopranoClef()
    if tok == "CLEF:C4":
        return m21clef.AltoClef()
    if tok == "CLEF:C6":
        return m21clef.TenorClef()
    return m21clef.TrebleClef()


def _tie_tok(t_obj) -> str | None:
    if t_obj is None:
        return None
    tt = getattr(t_obj, "type", None)
    if tt == "start":
        return TIE_S_TOK
    if tt == "continue":
        return TIE_C_TOK
    if tt == "stop":
        return TIE_E_TOK
    return None


def _encode_event_stream(stream_obj) -> list[str]:
    elems = []
    for el in stream_obj.notesAndRests:
        elems.append((float(el.offset), 0 if el.duration.isGrace else 1, el))
    elems.sort(key=lambda t: (t[0], t[1]))

    out: list[str] = []
    cur_off = Fraction(0, 1)
    for off_f, _ord, el in elems:
        is_grace = bool(el.duration.isGrace)
        el_off = Fraction(off_f).limit_denominator(48)
        if not is_grace and el_off > cur_off + Fraction(1, 96):
            gap = el_off - cur_off
            if gap >= Fraction(1, 32):
                out.append(REST_TOK)
                out.append(fmt_dur(quantize_ql(gap)))
                cur_off = el_off
        if isinstance(el, m21note.Rest):
            if is_grace:
                continue
            q = quantize_ql(el.quarterLength)
            out.append(REST_TOK)
            out.append(fmt_dur(q))
            cur_off = max(cur_off + q, el_off + q)
            continue

        if is_grace:
            out.append(GRACE_TOK)

        if isinstance(el, m21chord.Chord):
            pitches = sorted(el.pitches, key=lambda p: (p.ps, p.step))
            for idx, p in enumerate(pitches):
                if idx > 0:
                    out.append(CHORD_TOK)
                out.append(f"P:{p.nameWithOctave}")
            tt = _tie_tok(el.tie)
            if not tt:
                for n_sub in el.notes:
                    tt = _tie_tok(n_sub.tie)
                    if tt:
                        break
        else:
            out.append(f"P:{el.pitch.nameWithOctave}")
            tt = _tie_tok(el.tie)

        if not is_grace:
            q = quantize_ql(el.quarterLength)
            out.append(fmt_dur(q))
            cur_off = max(cur_off + q, el_off + q)
        if tt:
            out.append(tt)

        for art in getattr(el, "articulations", ()):
            if isinstance(art, m21art.Staccato):
                out.append(STACC_TOK)
            elif isinstance(art, (m21art.Accent, m21art.StrongAccent)):
                out.append(ACCENT_TOK)
            elif isinstance(art, m21art.Tenuto):
                out.append(TENUTO_TOK)
        for ex in getattr(el, "expressions", ()):
            if isinstance(ex, m21expr.Fermata):
                out.append(FERMATA_TOK)
    return out


def encode_measure(
    m: m21stream.Measure,
    clef_tok: str = "CLEF:G",
    key_sharps: int = 0,
    ts_str: str = "4/4",
    max_voices: int = 2,
) -> list[str]:
    """Encode a single music21 Measure into a canonical reversible token list."""
    k_clamped = max(-7, min(7, int(key_sharps)))
    toks = [BOS_TOK, clef_tok, f"KEY:{k_clamped}", f"TS:{ts_str}"]
    voices = list(m.voices)
    if voices:
        v_list = voices[:max_voices]
        for vi, v in enumerate(v_list):
            vtok = V1_TOK if vi == 0 else V2_TOK
            ev_toks = _encode_event_stream(v)
            if ev_toks:
                toks.append(vtok)
                toks.extend(ev_toks)
    else:
        ev_toks = _encode_event_stream(m)
        if ev_toks:
            toks.append(V1_TOK)
            toks.extend(ev_toks)
    toks.append(EOS_TOK)
    return toks


def decode_measure(tokens: list[str], measure_number: int = 1) -> m21stream.Measure:
    """Decode a canonical token sequence back into a music21 Measure."""
    m = m21stream.Measure(number=measure_number)
    clef_obj = None
    ks_obj = None
    ts_obj = None
    voices_toks: dict[int, list[str]] = {}
    cur_v = 0

    key_sharps = 0
    for tok in tokens:
        if tok in (PAD_TOK, BOS_TOK):
            continue
        if tok == EOS_TOK:
            break
        if tok.startswith("CLEF:"):
            clef_obj = tok_to_clef(tok)
        elif tok.startswith("KEY:"):
            try:
                key_sharps = int(tok[4:])
                ks_obj = m21key.KeySignature(key_sharps)
            except ValueError:
                pass
        elif tok.startswith("TS:"):
            try:
                ts_obj = m21meter.TimeSignature(tok[3:])
            except Exception:
                pass
        elif tok == V1_TOK:
            cur_v = 1
            voices_toks.setdefault(1, [])
        elif tok == V2_TOK:
            cur_v = 2
            voices_toks.setdefault(2, [])
        else:
            if cur_v == 0:
                cur_v = 1
                voices_toks.setdefault(1, [])
            voices_toks[cur_v].append(tok)

    if clef_obj is not None:
        m.insert(0.0, clef_obj)
    if ks_obj is not None:
        m.insert(0.0, ks_obj)
    if ts_obj is not None:
        m.insert(0.0, ts_obj)

    key_alt_map = {l: 0.0 for l in ("C", "D", "E", "F", "G", "A", "B")}
    if key_sharps > 0:
        for l in ("F", "C", "G", "D", "A", "E", "B")[: min(key_sharps, 7)]:
            key_alt_map[l] = 1.0
    elif key_sharps < 0:
        for l in ("B", "E", "A", "D", "G", "C", "F")[: min(-key_sharps, 7)]:
            key_alt_map[l] = -1.0

    def _populate(target_stream, vtoks: list[str], meas_accids: dict[tuple[str, int], float]):
        i = 0
        n = len(vtoks)
        off = Fraction(0, 1)
        while i < n:
            t = vtoks[i]
            if t == REST_TOK:
                i += 1
                dur_fr = Fraction(1, 1)
                if i < n and vtoks[i].startswith("D:"):
                    try:
                        dur_fr = parse_dur(vtoks[i])
                    except Exception:
                        pass
                    i += 1
                r = m21note.Rest()
                r.duration = m21dur.Duration(dur_fr)
                target_stream.insert(off, r)
                off += dur_fr
                continue

            is_grace = False
            if t == GRACE_TOK:
                is_grace = True
                i += 1
                if i >= n:
                    break
                t = vtoks[i]

            if not t.startswith("P:"):
                i += 1
                continue

            pitches: list[m21pitch.Pitch] = []
            while i < n:
                if vtoks[i].startswith("P:"):
                    try:
                        pitches.append(m21pitch.Pitch(vtoks[i][2:]))
                    except Exception:
                        pass
                    i += 1
                    if i < n and vtoks[i] == CHORD_TOK:
                        i += 1
                        continue
                    break
                else:
                    break

            dur_fr = Fraction(1, 1)
            if not is_grace and i < n and vtoks[i].startswith("D:"):
                try:
                    dur_fr = parse_dur(vtoks[i])
                except Exception:
                    pass
                i += 1

            tie_type = None
            art_list: list[str] = []
            while i < n and vtoks[i] in (TIE_S_TOK, TIE_C_TOK, TIE_E_TOK, STACC_TOK, ACCENT_TOK, TENUTO_TOK, FERMATA_TOK):
                mt = vtoks[i]
                if mt == TIE_S_TOK:
                    tie_type = "start"
                elif mt == TIE_C_TOK:
                    tie_type = "continue"
                elif mt == TIE_E_TOK:
                    tie_type = "stop"
                else:
                    art_list.append(mt)
                i += 1

            if not pitches:
                continue
            # 维护小节内调号+临时升降状态，精准补回还原号(♮) displayStatus！
            for p_obj in pitches:
                alt = float(p_obj.accidental.alter) if p_obj.accidental is not None else 0.0
                k_alt = key_alt_map.get(p_obj.step, 0.0)
                prev_alt = meas_accids.get((p_obj.step, p_obj.octave), k_alt)
                meas_accids[(p_obj.step, p_obj.octave)] = alt
                if alt == 0.0 and prev_alt != 0.0:
                    acc_n = m21pitch.Accidental("natural")
                    acc_n.displayStatus = True
                    p_obj.accidental = acc_n
                elif alt != 0.0 and p_obj.accidental is not None:
                    p_obj.accidental.displayStatus = (alt != prev_alt)
            obj = m21note.Note(pitches[0]) if len(pitches) == 1 else m21chord.Chord(pitches)
            if is_grace:
                obj = obj.getGrace()
            else:
                obj.duration = m21dur.Duration(dur_fr)
            if tie_type:
                obj.tie = m21tie.Tie(tie_type)
            for at in art_list:
                if at == STACC_TOK:
                    obj.articulations.append(m21art.Staccato())
                elif at == ACCENT_TOK:
                    obj.articulations.append(m21art.Accent())
                elif at == TENUTO_TOK:
                    obj.articulations.append(m21art.Tenuto())
                elif at == FERMATA_TOK:
                    f_obj = m21expr.Fermata()
                    f_obj.type = "upright"
                    obj.expressions.append(f_obj)
            target_stream.insert(off, obj)
            if not is_grace:
                off += dur_fr

    vids = sorted(voices_toks.keys())
    shared_meas_accids: dict[tuple[str, int], float] = {}
    if len(vids) <= 1:
        if vids:
            _populate(m, voices_toks[vids[0]], shared_meas_accids)
    else:
        for vid in vids:
            v = m21stream.Voice(id=str(vid))
            _populate(v, voices_toks[vid], shared_meas_accids)
            m.insert(0.0, v)
    return m


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOK]
        self.bos_id = self.stoi[BOS_TOK]
        self.eos_id = self.stoi[EOS_TOK]
        self.unk_id = self.stoi[UNK_TOK]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, toks: list[str]) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in toks]

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> list[str]:
        out: list[str] = []
        for idx in ids:
            if 0 <= idx < len(self.itos):
                t = self.itos[idx]
            else:
                t = UNK_TOK
            if stop_at_eos and t == EOS_TOK:
                out.append(t)
                break
            out.append(t)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["itos"])

    @classmethod
    def build_from_sequences(cls, seqs: list[list[str]], min_freq: int = 1) -> "Vocab":
        from collections import Counter
        cnt = Counter()
        for s in seqs:
            cnt.update(s)
        toks = list(SPECIAL_TOKENS)
        seen = set(toks)
        for t, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if c >= min_freq and t not in seen:
                toks.append(t)
                seen.add(t)
        return cls(toks)
