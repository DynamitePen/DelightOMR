"""scripts/calibrate_cost.py — 错误代价模型的经验校准(实测级联影响,替代手填权重)。

方法:
    1. 把每份 MusicXML 解析成"图形化"音符表(step/octave/显式升降号/时值/附点/三连音/小节),
       用与识别器同款的确定性解码器(调号映射 + 小节内临时号继承)解析出真值音高;
    2. 对每类符号注入"单点错误"(漏一个临时号 / 漏一次调号变化 / 谱号错 / 漏附点 / 漏三连音
       / 漏延音线 / 漏力度 / 漏音符头),重新解析,统计被级联改动的音符数;
    3. 以"漏一个音符头 = 1"归一化,得到经验权重表,与手填表对比。

用法:
    python scripts/calibrate_cost.py --input D:/omr_data/clean --n 200 --out data/cost_calibration.json
"""
import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from music21 import converter  # noqa: E402

STEP_IDX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}


def key_alter_map(sharps: int) -> dict:
    """调号(按升降号个数)→ {step: alter}。"""
    order = ["F", "C", "G", "D", "A", "E", "B"]
    m = {}
    if sharps > 0:
        for s in order[:sharps]:
            m[s] = 1
    elif sharps < 0:
        for s in reversed(order[: -sharps]):
            m[s] = -1
    return m


def base_midi(step, octave):
    return 12 * (int(octave) + 1) + STEP_IDX[step]


def extract_notes(score):
    """→ 图形化音符列表 [{part, measure, onset, dur, dots, step, octave, alter, tuplet, tie_start}]"""
    notes = []
    for pi, part in enumerate(score.parts):
        for m in part.getElementsByClass("Measure"):
            mn = m.number
            for n in m.notes:
                if n.isRest:
                    continue
                p = n.pitches[0] if hasattr(n, "pitches") else n.pitch
                acc = p.accidental
                alter = acc.alter if acc is not None else None
                notes.append({
                    "part": pi, "measure": mn,
                    "onset": float(n.offset), "dur": float(n.duration.quarterLength),
                    "dots": int(n.duration.dots or 0),
                    "step": p.step, "octave": p.octave, "alter": alter,
                    "tuplet": bool(getattr(n.duration, "tuplets", ())),
                    "tie_start": bool(n.tie and n.tie.type in ("start", "continue")),
                })
    return notes


def measure_keys(score):
    """→ {measure_number: sharps}(调号变化点,含继承)。"""
    keys = {}
    cur = 0
    for part in score.parts:
        for m in part.getElementsByClass("Measure"):
            ks = m.getElementsByClass("KeySignature")
            if ks:
                cur = ks[-1].sharps
            keys.setdefault(m.number, cur)
    return keys


def resolve(notes, keys, drop_alter=None, miss_key_measure=None, clef_shift=None,
            drop_dot_idx=None, drop_tuplet_measures=None):
    """用识别器同款解码器解析 midi(可注入单点错误)。

    返回 list[(midi, onset, dur)]。
    """
    by_measure = defaultdict(list)
    for i, n in enumerate(notes):
        by_measure[n["measure"]].append((i, n))
    out = {}
    for mn in sorted(by_measure):
        sharps = keys.get(mn, 0)
        if miss_key_measure is not None and mn >= miss_key_measure:
            prev = [k for k in keys if k < miss_key_measure]
            sharps = keys[max(prev)] if prev else 0
        key_map = key_alter_map(sharps)
        accid = {}  # 小节内临时号继承 {(step, octave): alter}
        for i, n in by_measure[mn]:
            step, octave = n["step"], n["octave"]
            alter = n["alter"]
            if drop_alter is not None and i == drop_alter:
                alter = None
            if clef_shift is not None and n["onset"] >= clef_shift:
                # 谱号错 = 同一位置解读成不同的音级 → step 平移一个常量
                shift = 2  # treble↔bass 差 2 个音级(简化:整页按一个谱号错处理)
                idx = (STEP_IDX[step] + shift) % 7
                step = [s for s in STEP_IDX if STEP_IDX[s] == idx][0]
                octave = int(octave) + (STEP_IDX[n["step"]] + shift) // 7
            if alter is not None:
                accid[(step, octave)] = alter
                a = alter
            elif (step, octave) in accid:
                a = accid[(step, octave)]
            else:
                a = key_map.get(step, 0)
            dur = n["dur"]
            if drop_dot_idx is not None and i == drop_dot_idx and n["dots"] > 0:
                dur = dur * 2 / 3  # 去掉一个附点:1.5q → 1q
            if drop_tuplet_measures is not None and mn in drop_tuplet_measures and n["tuplet"]:
                dur = dur * 3 / 2  # 三连音去掉:2/3 → 1 份
            out[i] = (base_midi(step, octave) + a, n["onset"], dur)
    # onset 按小节内累计时值重算(模拟时值变化引起的 onset 漂移)
    res = []
    for mn in sorted(by_measure):
        t = 0.0
        for i, n in sorted(by_measure[mn], key=lambda x: x[1]["onset"]):
            midi, _, dur = out[i]
            res.append((midi, t, dur))
            t += dur
    return res


def changed(a, b):
    return sum(1 for x, y in zip(a, b) if abs(x[0] - y[0]) > 1e-9
               or abs(x[1] - y[1]) > 1e-9 or abs(x[2] - y[2]) > 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="D:/omr_data/clean")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/cost_calibration.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.input + "/**/*.musicxml", recursive=True))
    random.seed(0)
    random.shuffle(files)
    files = files[: args.n]
    print(f"校准语料: {len(files)} 份", flush=True)

    stats = defaultdict(list)  # type → 每次注入的改动音符数

    for f in files:
        try:
            score = converter.parse(f)
        except Exception:
            continue
        notes = extract_notes(score)
        keys = measure_keys(score)
        if len(notes) < 20:
            continue
        gt = resolve(notes, keys)

        # 基线:漏一个音符头 = 1 个音符消失
        stats["notehead"].append(1.0)

        # 漏一个显式临时号
        alters = [i for i, n in enumerate(notes) if n["alter"] is not None]
        for i in random.sample(alters, min(len(alters), 10)):
            stats["accidental"].append(changed(gt, resolve(notes, keys, drop_alter=i)))

        # 漏一次调号变化(按降回前一个调号处理)
        key_changes = sorted(set(keys.values()))
        change_ms = [mn for mn in sorted(keys) if keys[mn] != keys.get(mn - 1)]
        for mn in change_ms[:3]:
            stats["keySignature"].append(changed(gt, resolve(notes, keys, miss_key_measure=mn)))

        # 谱号错(整页按一个谱号偏移处理,从曲中某点开始)
        for onset in [notes[len(notes) // 3]["onset"]]:
            stats["clef"].append(changed(gt, resolve(notes, keys, clef_shift=onset)))

        # 漏一个附点
        dots = [i for i, n in enumerate(notes) if n["dots"] > 0]
        for i in random.sample(dots, min(len(dots), 10)):
            stats["augmentationDot"].append(changed(gt, resolve(notes, keys, drop_dot_idx=i)))

        # 漏一个三连音组
        tup_ms = sorted({n["measure"] for n in notes if n["tuplet"]})
        for mn in tup_ms[:3]:
            stats["tuplet"].append(changed(gt, resolve(notes, keys, drop_tuplet_measures={mn})))

        # 延音线 / 力度:音符级无改动(诚实记录,层级不同的信号)
        ties = [n for n in notes if n["tie_start"]]
        if ties:
            stats["tie"].append(0.0)
        stats["dynamic"].append(0.0)

    # 归一化:以 notehead=1
    weights = {}
    base = sum(stats["notehead"]) / len(stats["notehead"])
    for k, v in stats.items():
        weights[k] = round(sum(v) / len(v) / base, 3)

    hand = {"keySignature": 10, "clef": 10, "accidental": 5, "timeSignature": 4,
            "augmentationDot": 3, "tuplet": 3, "slur": 2, "tie": 2, "hairpin": 2,
            "notehead": 1, "dynamic": 1, "stem": 0.5}
    print("\n=== 经验校准 vs 手填 ===")
    print(f"{'符号':18s} {'实测权重':>8s} {'手填':>6s}  {'样本数':>6s}")
    for k in sorted(weights, key=lambda x: -weights[x]):
        h = hand.get(k, "-")
        print(f"{k:18s} {weights[k]:>8.2f} {str(h):>6s}  {len(stats[k]):>6d}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"weights": weights, "per_error_counts": {k: v for k, v in stats.items()},
         "n_pieces": len(files), "hand_picked": hand},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果: {args.out}")


if __name__ == "__main__":
    main()
