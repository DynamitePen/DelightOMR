"""对大模型输出的 MusicXML 打分(与真值同协议,与 Audiveris 结果直接可比)。

用法:
    python scripts/astra_score.py --kit data/astra_kit [--out data/astra_kit/report.json]
产物:report.csv(每页一行)、summary.json(均值)、compare.txt(与 Audiveris 均值对比,若存在)。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.evaluate import metrics_with_hyp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default="data/astra_kit")
    ap.add_argument("--audiveris-report", default="data/pipeline_pool5/report.csv",
                    help="Audiveris 对照报告(可选,自动找同页)")
    args = ap.parse_args()

    kit = Path(args.kit)
    index = json.loads((kit / "index.json").read_text(encoding="utf-8"))
    rows = []
    for item in index:
        png = kit / "images" / item["image"]
        src = Path(item["source_path"])
        hyp_files = list((kit / "results").glob(f"{png.stem}*"))
        if not hyp_files:
            rows.append({"page": item["image"], "error": "无模型输出"})
            continue
        try:
            hyp = converter.parse(hyp_files[0]).flatten()
            m = metrics_with_hyp(src, png, hyp)
            rows.append({"page": item["image"], **m})
            print(f"  {item['image']}: note_f1={m.get('note_f1')} "
                  f"dyn_f1={m.get('dyn_f1')} "
                  f"vel_mae_flat={m.get('velocity_mae_flat_baseline')} "
                  f"vel_mae_exp={m.get('velocity_mae_expressive')}")
        except Exception as e:
            rows.append({"page": item["image"], "error": str(e)})
            print(f"  {item['image']}: [error] {e}", file=sys.stderr)

    # 去除隐藏键
    clean = [{k: v for k, v in r.items() if not str(k).startswith("_")} for r in rows]

    def mean(key):
        vals = [r[key] for r in clean if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "model": "待填(如 Astra 6.3)",
        "n_pages": len(clean),
        "note_f1_mean": mean("note_f1"),
        "dyn_f1_mean": mean("dyn_f1"),
        "velocity_mae_flat_baseline_mean": mean("velocity_mae_flat_baseline"),
        "velocity_mae_expressive_mean": mean("velocity_mae_expressive"),
        "velocity_r_expressive_mean": mean("velocity_r_expressive"),
    }
    out = kit / "report.json"
    out.write_text(json.dumps({"summary": summary, "per_page": clean},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    with (kit / "report.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["page", "error", "note_f1", "dyn_f1", "dyn_truth", "dyn_hyp",
                  "hairpin_truth", "hairpin_hyp", "velocity_mae_flat_baseline",
                  "velocity_mae_expressive", "velocity_r_expressive"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(clean)

    # 与 Audiveris 对照
    ar = Path(args.audiveris_report)
    if ar.is_file():
        arows = {r["page"]: r for r in csv.DictReader(ar.open(encoding="utf-8"))}
        lines = ["=== 三方对比(同页同协议) ==="]
        for r in clean:
            a = arows.get(r["page"])
            if a:
                lines.append(
                    f"{r['page'][:40]:42s} | 音符F1: Astra={r.get('note_f1')}  "
                    f"Audiveris={a.get('note_f1')} | 力度F1: Astra={r.get('dyn_f1')}  "
                    f"Audiveris={a.get('dyn_f1')}")
        (kit / "compare.txt").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))

    print(f"\n评分完成: {kit / 'report.json'}")


if __name__ == "__main__":
    main()
