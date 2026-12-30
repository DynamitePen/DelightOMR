"""MVP 实验闭环:符号源 → 渲染(300 DPI)→ Audiveris 识别 → 表情 MIDI → 自动评测 → 汇总报告。

每张页面的完整流程:
    render@120 → PNG → Audiveris → .mxl → 表情渲染器 → .mid
              └→ 与符号源真值对比(音符F1 / 力度F1 / hairpin / velocity MAE+相关系数)
产物:
    data/pipeline_run/
        <源名>/png/           渲染的谱面图像
        <源名>/mxl/<页>.mxl    Audiveris 识别的 MusicXML
        <源名>/midi/<页>.mid   表情 MIDI
        report.csv             每页一行指标
        summary.json           汇总

用法:
    python scripts/pipeline.py --sources data/eval_sources --limit 6
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import verovio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cli import PYTHON  # noqa: E402
from omr.recognize import recognize_to_dir  # noqa: E402,F401
from evaluate import evaluate_pair, pair_images, page_no_of, compute_metrics  # noqa: E402
from render_scores import main as render_main  # noqa: E402  (改用子进程更稳)

SRC_EXTS = {".xml", ".musicxml", ".krn", ".mxl"}


def render_source(src: Path, out_dir: Path, scale: int = 120):
    """渲染单源所有页;返回 PNG 列表。"""
    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "render_scores.py"),
                    "--input", str(src), "--out", str(out_dir),
                    "--scale", str(scale)],
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=1800)
    return sorted(out_dir.glob("*.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/eval_sources", help="符号源目录")
    ap.add_argument("--out", default="data/pipeline_run", help="输出目录")
    ap.add_argument("--scale", type=int, default=120, help="渲染比例(120≈300 DPI)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter", default="")
    ap.add_argument("--cv-boost", action="store_true", help="跑 CV 补检对比列")
    ap.add_argument("--templates", default="data/templates")
    args = ap.parse_args()

    src_dir = Path(args.sources)
    sources = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in SRC_EXTS)
    if args.filter:
        sources = [s for s in sources if args.filter in s.name]
    if args.limit:
        sources = sources[:args.limit]
    print(f"实验源数: {len(sources)}")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    fieldnames = ["source", "page", "midi", "secs", "error", "note_f1", "dyn_f1",
                  "dyn_truth", "dyn_hyp", "hairpin_truth", "hairpin_hyp",
                  "velocity_mae_flat_baseline", "velocity_mae_expressive",
                  "velocity_r_expressive",
                  "dyn_f1_boost", "hairpin_hyp_boost",
                  "velocity_mae_expressive_boost", "midi_boost"]
    rep = out_root / "report.csv"
    with rep.open("w", newline="", encoding="utf-8") as f:  # 先写表头,之后逐行追加(崩溃不丢数据)
        csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writeheader()

    for si, src in enumerate(sources, 1):
        work = out_root / src.stem
        print(f"\n=== [{si}/{len(sources)}] {src.name} ===")
        try:
            pngs = render_source(src, work / "png", args.scale)
        except Exception as e:
            print(f"  [fail] 渲染异常: {e}")
            continue
        if not pngs:
            print("  [fail] 渲染失败,跳过")
            continue
        print(f"  渲染 {len(pngs)} 页 @scale{args.scale}")
        for png in pngs:
            t0 = time.time()
            try:
                m = evaluate_pair(src, png, work / "mxl")
            except Exception as e:
                m = {"error": str(e)}
            # 表情 MIDI(用 evaluate 缓存的 .mxl)
            midi_path = None
            mxl = []
            try:
                mxl = sorted((work / "mxl" / png.stem / "mxl").glob("*.mxl"))
                if mxl:
                    midi_path = work / "midi" / f"{png.stem}.mid"
                    midi_path.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "expressive_midi.py"),
                                    "--input", str(mxl[0]), "--out", str(midi_path)],
                                   check=False, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=600)
                    if not midi_path.is_file():
                        midi_path = None
            except Exception as e:
                print(f"  [warn] MIDI 导出异常: {e}", file=sys.stderr)
            row = {"source": src.name, **m}
            row["page"] = png.stem  # 覆盖 m 里的页码,用页面文件名
            row["midi"] = str(midi_path) if midi_path else ""
            row["secs"] = round(time.time() - t0, 1)
            # ---- CV 补检对比(可选)----
            if args.cv_boost and mxl and "error" not in m and m.get("_truth_notes") is not None:
                try:
                    from cv_boost import boost
                    from music21 import converter as m21conv
                    boosted_mxl = work / "boost" / f"{png.stem}.mxl"
                    r = boost(png, mxl[0], boosted_mxl, Path(args.templates))
                    bflat = m21conv.parse(boosted_mxl).flatten()
                    bm = compute_metrics(m["_truth_notes"], m["_truth_dyn"],
                                         m["_truth_wedges"], m["_page_end"], bflat)
                    row["dyn_f1_boost"] = bm["dyn_f1"]
                    row["hairpin_hyp_boost"] = bm["hairpin_hyp"]
                    row["velocity_mae_expressive_boost"] = bm["velocity_mae_expressive"]
                    # 补检版 MIDI
                    bmidi = work / "boost" / f"{png.stem}.mid"
                    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "expressive_midi.py"),
                                    "--input", str(boosted_mxl), "--out", str(bmidi)],
                                   check=False, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=600)
                    row["midi_boost"] = str(bmidi) if bmidi.is_file() else ""
                    print(f"    [boost] 补检注入 {r['n_added_dyn']} 力度/{r['n_added_hairpin']} hairpin,"
                          f" dyn_f1 {m.get('dyn_f1')}→{bm['dyn_f1']},"
                          f" vel_mae {m.get('velocity_mae_expressive')}→{bm['velocity_mae_expressive']}")
                except Exception as e:
                    print(f"    [warn] 补检异常: {e}", file=sys.stderr)
            rows.append(row)
            with rep.open("a", newline="", encoding="utf-8") as f:  # 逐行落盘
                csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writerow(row)
            print(f"  {png.name}: note_f1={m.get('note_f1')} "
                  f"dyn_f1={m.get('dyn_f1')} "
                  f"vel_mae_flat={m.get('velocity_mae_flat_baseline')} "
                  f"vel_mae_exp={m.get('velocity_mae_expressive')} "
                  f"({row['secs']}s)")

    # 汇总
    def mean(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "n_sources": len(sources), "n_pages": len(rows),
        "note_f1_mean": mean("note_f1"), "dyn_f1_mean": mean("dyn_f1"),
        "velocity_mae_flat_baseline_mean": mean("velocity_mae_flat_baseline"),
        "velocity_mae_expressive_mean": mean("velocity_mae_expressive"),
        "velocity_r_expressive_mean": mean("velocity_r_expressive"),
        "midi_exported": sum(1 for r in rows if r.get("midi")),
    }
    if args.cv_boost:
        summary.update({
            "dyn_f1_boost_mean": mean("dyn_f1_boost"),
            "velocity_mae_expressive_boost_mean": mean("velocity_mae_expressive_boost"),
        })
    rep = out_root / "report.csv"
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MVP 实验汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告: {rep}  汇总: {out_root / 'summary.json'}")

    # 自动生成可读评测报告
    subprocess.run([str(PYTHON), str(ROOT / "scripts" / "make_report.py"),
                    "--dir", str(out_root)],
                   check=False, timeout=300)
    print("MVP 实验闭环完成:report.md + report_chart.png + report.csv + summary.json")


if __name__ == "__main__":
    main()
