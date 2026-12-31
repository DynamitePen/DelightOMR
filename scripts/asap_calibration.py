from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402
"""真人演奏 velocity 校准:用 ASAP 的 1067 个真实钢琴演奏,检验我们的渲染参数。

对每个力度记号/hairpin/句尾,统计真人实际弹出的 velocity 分布,与
omr/expression 的手工参数(LEVEL_VELOCITY、hairpin 线性插值、句尾收束)对照。

映射方式:(n)ASAP 的 midi_score.mid 与 midi_performance.mid 逐音符对齐
(索引一一对应)——XML 力度记号的 beat → score midi 里该 beat 起音的音符索引
→ performance 同索引音符的 velocity。

用法:
    python scripts/asap_calibration.py --asap D:/omr_data/asap-dataset-master
        --composers Chopin,Bach --out data/asap_calibration
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.expression import velocity_of, DYNAMIC_LEVELS, LEVEL_VELOCITY  # noqa: E402


def score_dynamics(xml_path):
    """XML → [(beat, value)] 力度事件;→ [(start_beat, end_beat, dir)] hairpin。"""
    try:
        flat = converter.parse(xml_path).flatten()
    except Exception:
        return [], []
    dyns, wedges = [], []
    for d in flat.getElementsByClass("Dynamic"):
        try:
            b = float(d.getOffsetInHierarchy(flat))
        except Exception:
            continue
        dyns.append((b, (d.value or "").lower()))
    dyns.sort()
    for w in flat.getElementsByClass("DynamicWedge"):
        try:
            start = float(w.getOffsetInHierarchy(flat))
        except Exception:
            continue
        direction = +1 if w.__class__.__name__ == "Crescendo" else -1
        end = None
        for b, _v in dyns:
            if b > start + 1e-6:
                end = b
                break
        if end is not None:
            wedges.append((start, end, direction))
    return dyns, wedges


def midi_notes(midi_path):
    """→ [(onset_beat, midi_pitch, velocity)]。"""
    try:
        flat = converter.parse(midi_path).flatten()
    except Exception:
        return []
    notes = [(float(n.getOffsetInHierarchy(flat)),
              (n.pitches[0].midi if hasattr(n, "pitches") else n.pitch.midi),
              int(n.volume.velocity)) for n in flat.notes if not n.isRest]
    notes.sort()
    return notes


def parse_match(match_path):
    """解析 .match:n→ [(start_beat, end_beat, velocity)] 对齐表。"""
    rows = []
    for line in Path(match_path).read_text(encoding="utf-8").splitlines():
        if "snote(" not in line or ")-note(" not in line:
            continue
        left, right = line.split(")-note(")
        lf = left.split(",")
        rf = right.split(",")
        try:
            # snote 行尾有 "[]" 占位:倒数第3/第2位才是起止拍
            start = float(lf[-3])
            end = float(lf[-2])
            vel = int(float(rf[-1].rstrip(").")))
        except (ValueError, IndexError):
            continue
        rows.append((start, end, vel))
    rows.sort()
    return rows


def perf_velocity_at(align_rows, beat):
    """beat → performance velocity(.match 对齐,和弦取最大值=旋律强调)。"""
    cands = [r for r in align_rows
             if r[0] <= beat < r[1] or (abs(r[0] - r[1]) < 1e-9 and abs(r[0] - beat) <= 0.25)]
    if not cands:
        if not align_rows:
            return None
        # 取 start 最近的音符(±0.5 拍内)
        cands = [r for r in align_rows if abs(r[0] - beat) <= 0.5]
        if not cands:
            return None
    start_min = min(r[0] for r in cands)
    return max(r[2] for r in cands if r[0] <= start_min + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap", default=rstr(DATA_ROOT / "asap-dataset-master"))
    ap.add_argument("--composers", default="Chopin,Bach")
    ap.add_argument("--out", default="data/asap_calibration")
    ap.add_argument("--max-pieces", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.asap)
    composers = [c.strip() for c in args.composers.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    value_stats = {}       # value -> [velocities]
    hairpin_slopes = {"cresc": [], "dim": []}
    phrase_taper = []      # 小节末音符 velocity / 前音符 velocity
    our_params = {v: velocity_of(v) for v in DYNAMIC_LEVELS}

    pieces = 0
    for comp in composers:
        cdir = root / comp
        if not cdir.is_dir():
            print(f"[warn] 无作曲家目录 {comp}")
            continue
        for xml in sorted(cdir.rglob("xml_score.musicxml")):
            piece_dir = xml.parent
            s_midi = piece_dir / "midi_score.mid"
            perf_midis = sorted(p for p in piece_dir.glob("*.mid")
                                if p.name != "midi_score.mid")
            if not (s_midi and perf_midis):
                continue
            dyns, wedges = score_dynamics(xml)
            if not dyns:
                continue
            for p_midi in perf_midis:  # 每个演奏独立采样
                match = piece_dir / (p_midi.stem + ".match")
                if not match.is_file():
                    continue
                align = parse_match(match)
                if len(align) < 10:
                    continue
                for b, v in dyns:
                    vel = perf_velocity_at(align, b)
                    if vel is not None:
                        value_stats.setdefault(v, []).append(vel)
                for start, end, direction in wedges:
                    v1 = perf_velocity_at(align, start)
                    v2 = perf_velocity_at(align, end)
                    if v1 is not None and v2 is not None:
                        key = "cresc" if direction > 0 else "dim"
                        hairpin_slopes[key].append(
                            (v2 - v1) / max(end - start, 1e-6))
                # 句尾收束:小节末两音符 velocity 比
                measure_end = 3.75
                by_beat = sorted({r[0] for r in align})
                for i in range(1, len(by_beat)):
                    b0, b1 = by_beat[i - 1], by_beat[i]
                    if b1 % 4.0 < 1e-9 and b0 % 4.0 >= 3.0:
                        v0 = perf_velocity_at(align, b0)
                        v1v = perf_velocity_at(align, b1)
                        if v0 and v1v:
                            phrase_taper.append(v1v / v0)
                pieces += 1
                if args.max_pieces and pieces >= args.max_pieces:
                    break
            if args.max_pieces and pieces >= args.max_pieces:
                break
        if args.max_pieces and pieces >= args.max_pieces:
            break
        print(f"{comp}: 累计 {pieces} 首", flush=True)

    def agg(vals):
        if not vals:
            return None
        vals = sorted(vals)
        n = len(vals)
        import statistics
        return {"n": n, "median": round(statistics.median(vals), 1),
                "mean": round(statistics.mean(vals), 1),
                "p25": round(vals[n // 4], 1), "p75": round(vals[3 * n // 4], 1)}

    report = {
        "pieces": pieces,
        "our_level_velocity": our_params,
        "performed_by_value": {v: agg(l) for v, l in sorted(value_stats.items())},
        "hairpin_slopes_per_beat": {k: agg(l) for k, l in hairpin_slopes.items()},
        "phrase_taper_ratio": agg(phrase_taper),
        "raw_value_stats": {v: sorted(l) for v, l in value_stats.items()},
    }
    (out / "calibration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 真人演奏 vs 我们的参数 ===")
    print(f"样本: {pieces} 首")
    for v in sorted(our_params):
        perf = report["performed_by_value"].get(v)
        perf_s = f"中位 {perf['median']} [P25 {perf['p25']}, P75 {perf['p75']}]" if perf else "无样本"
        print(f"  {v:5s}: 我们={our_params[v]:3d} | 真人={perf_s}")
    for k in ("cresc", "dim"):
        s = report["hairpin_slopes_per_beat"].get(k)
        print(f"  hairpin {k}: 真人每拍 velocity 变化 {s}")
    print(f"  句尾收束比(末音/前音): {report['phrase_taper_ratio']}")


if __name__ == "__main__":
    main()
