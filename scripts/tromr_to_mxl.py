"""TrOMR 原始三流(rhythm/pitch/lift)→ MusicXML。

格式语义(从 NetEase/Polyphonic-TrOMR 源码确认):
- rhythm 流按时间顺序,`|` = 拍步分隔(网格 = 十六分音符,0.25 拍/步);
  `note-<时长>`、`rest-<时长>`、`barline`、`clef-G2/F4`、`keySignature-*` 等 token;
- pitch/lift 流与 rhythm 流逐 token 平行(`nonote` 表示非音符位);
- 同一拍步内多个 note = 和弦。
时长:sixteenth=.25 eighth=.5 quarter=1 half=2 whole=4,带 `.` = ×1.5。
"""
import argparse
import json
import re
import sys
from pathlib import Path

from music21 import chord, clef, key, meter, note, stream

DUR = {"sixteenth": 0.25, "eighth": 0.5, "quarter": 1.0,
       "half": 2.0, "whole": 4.0}
KEYMAP = {"CM": (0, "major"), "Am": (0, "minor"),
          "GM": (1, "major"), "DM": (2, "major"), "AM": (3, "major"),
          "EM": (4, "major"), "BM": (5, "major"), "F#M": (6, "major"),
          "FM": (-1, "major"), "BbM": (-2, "major"), "EbM": (-3, "major"),
          "AbM": (-4, "major"), "DbM": (-5, "major")}
LIFT = {"lift_N": "", "lift_#": "#", "lift_b": "-", "lift_##": "##",
        "lift_bb": "--", "lift_null": ""}


def parse_dur(tok: str) -> float:
    dotted = tok.endswith(".")
    base = tok[:-1] if dotted else tok
    d = DUR.get(base)
    if d is None:
        return 0.25
    return d * 1.5 if dotted else d


def streams_to_events(rhythm, pitch, lift):
    """→ [{onset, dur, midi|None(休止), accidental}], 以及 clef/key 信息。

    两种模式(实测定案):
    - 网格模式(含 '|'):'|' 每步 +0.25 拍,同格多个 note = 和弦;
    - 顺序模式(无 '|'):每个 note/rest 按自身时值推进(单声部常如此)。
    """
    events = []
    clefs, keys = [], []
    onset = 0.0
    grid = "|" in rhythm
    for i, tok in enumerate(rhythm):
        if tok == "|":
            onset += 0.25
            continue
        if tok.startswith("clef-"):
            clefs.append(tok.split("-")[1])
            continue
        if tok.startswith("keySignature-"):
            keys.append(tok.split("-")[1])
            continue
        if tok == "barline":
            events.append({"barline": True, "onset": onset})
            continue
        if tok.startswith("timeSignature-"):
            continue
        if tok.startswith("note-"):
            dur = parse_dur(tok[len("note-"):])
            ptok = pitch[i] if i < len(pitch) else "nonote"
            ltok = lift[i] if i < len(lift) else "lift_null"
            if ptok.startswith("note-"):
                step = ptok[len("note-"):]  # 如 C2N / A3#
                acc = LIFT.get(ltok, "")
                if step.endswith(("N", "#", "b")):
                    step, model_acc = step[:-1], step[-1]
                    acc = "" if model_acc == "N" else ("#" if model_acc == "#" else "-")
                events.append({"onset": onset, "dur": dur,
                               "step": step, "accidental": acc})
            if not grid:
                onset += dur  # 顺序模式:按自身时值推进
            continue
        if tok.startswith("rest-"):
            dur = parse_dur(tok[len("rest-"):])
            events.append({"onset": onset, "dur": dur, "rest": True})
            if not grid:
                onset += dur
    return events, clefs, keys


def events_to_score(events, clefs, keys):
    sc = stream.Score()
    part = stream.Part()
    if keys:
        fifths, mode = KEYMAP.get(keys[0], (0, "major"))
        part.insert(0, key.KeySignature(fifths))
        part.insert(0, meter.TimeSignature("4/4"))
    if clefs:
        part.insert(0, clef.TrebleClef() if clefs[0] == "G2" else clef.BassClef())
    # 按 onset 分组(和弦),按 barline 切小节(4/4)
    notes_at = {}
    barlines = sorted(e["onset"] for e in events if e.get("barline"))
    for e in events:
        if e.get("barline"):
            continue
        notes_at.setdefault(e["onset"], []).append(e)
    cur_measure = stream.Measure()
    part.append(cur_measure)
    last_onset = 0.0
    for onset in sorted(notes_at):
        items = notes_at[onset]
        # 切小节:越过 barline
        for b in barlines:
            if last_onset < b <= onset:
                cur_measure = stream.Measure()
                part.append(cur_measure)
                break
        objs = []
        for it in items:
            if it.get("rest"):
                objs.append(note.Rest(quarterLength=it["dur"]))
            else:
                n = note.Note(f"{it['step']}{it['accidental']}")
                n.quarterLength = it["dur"]
                objs.append(n)
        if len(objs) == 1:
            cur_measure.insert(onset % 4.0, objs[0])
        else:
            ch = chord.Chord([o for o in objs if isinstance(o, note.Note)])
            ch.quarterLength = max(o.quarterLength for o in objs if isinstance(o, note.Note))
            cur_measure.insert(onset % 4.0, ch)
        last_onset = onset
    sc.append(part)
    return sc


def streams_to_mxl(rhythm, pitch, lift, out_path):
    events, clefs, keys = streams_to_events(rhythm, pitch, lift)
    sc = events_to_score(events, clefs, keys)
    sc.write("musicxml", out_path)
    n_notes = sum(1 for e in events if "step" in e)
    n_rests = sum(1 for e in events if e.get("rest"))
    return {"notes": n_notes, "rests": n_rests, "clefs": clefs, "keys": keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", help="TrOMR 三流 JSON 文件 {rhythm,pitch,lift}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.streams).read_text(encoding="utf-8"))
    stats = streams_to_mxl(data["rhythm"], data["pitch"], data["lift"],
                           Path(args.out))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
