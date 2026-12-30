"""自动评测报告生成器:summary.json + report.csv → 可读 Markdown 报告 + 指标图。

用法:
    python scripts/make_report.py --dir data/pipeline_run_mikro [--title 标题]
"""
import argparse
import csv
import json
from pathlib import Path

REPORT_TMPL = """# {title}

> 自动生成于 {date} · 识别后端:Audiveris(零训练复用)· 评测协议与指标对任意识别后端一致,可直接替换后端对比。

## 汇总

| 指标 | 值 |
|---|---|
| 评测页数 | {n_pages} |
| 音符 F1(均值) | {note_f1} |
| 力度记号 F1(均值) | {dyn_f1} |
| velocity MAE · 平板 MIDI 基线 | {mae_flat} |
| velocity MAE · 表情渲染(本项目) | {mae_exp} |
| velocity Pearson r · 表情渲染 | {r_exp} |
| 成功导出表情 MIDI | {midi} 页 |

{conclusion}

## 每页明细

| 页面 | 音符F1 | 力度F1 | 真值力度 | 识别力度 | 真值hairpin | 识别hairpin | vel MAE 平板 | vel MAE 表情 | r |
|---|---|---|---|---|---|---|---|---|---|---|
{rows}

## 指标图

![指标对比](report_chart.png)

## 说明

- **音符 F1**:音高相等且 onset 差 ≤0.5 拍的匹配率;
- **力度 F1**:力度值与位置均匹配;
- **vel MAE 平板基线** = 现有工具默认行为(velocity 恒 80);**vel MAE 表情** = 本项目表情渲染器;
- MAE 越低越好、r 越接近 1 越好;MAE(表情) < MAE(平板) 即证明"表情渲染"带来了真实收益。
"""


def build_conclusion(s: dict) -> str:
    lines = []
    mae_f, mae_e = s.get("velocity_mae_flat_baseline_mean"), s.get("velocity_mae_expressive_mean")
    if mae_f is not None and mae_e is not None:
        if mae_e < mae_f:
            lines.append(f"✅ 在识别出表情记号的页面上,表情渲染把 velocity 平均误差 "
                         f"从 {mae_f} 降到 {mae_e}(下降 {round((1 - mae_e / mae_f) * 100, 1)}%)。")
        else:
            lines.append(f"⚠️ 本批页面表情渲染未优于平板基线(MAE {mae_e} vs {mae_f})"
                         f"——通常因为识别层漏检了力度记号,需补检模块。")
    nf = s.get("note_f1_mean")
    if nf is not None:
        lines.append(f"音符 F1 均值 {nf}:低于 0.8 时优先排查图像分辨率(建议 ≥300 DPI)"
                     f"与识别层;评测协议本身不背锅。")
    lines.append("替换识别后端(如更小的自定义模型)时,用同一批评测集与同一指标表即可直接对比。")
    return "\n".join(f"- {l}" for l in lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="pipeline 输出目录(含 summary.json/report.csv)")
    ap.add_argument("--title", default="OMR 表情 MIDI 实验评测报告")
    args = ap.parse_args()

    d = Path(args.dir)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((d / "report.csv").open(encoding="utf-8")))

    row_lines = []
    for r in rows:
        row_lines.append(
            f"| {r.get('page', '?')} | {r.get('note_f1', '')} | {r.get('dyn_f1', '')} "
            f"| {r.get('dyn_truth', '')} | {r.get('dyn_hyp', '')} "
            f"| {r.get('hairpin_truth', '')} | {r.get('hairpin_hyp', '')} "
            f"| {r.get('velocity_mae_flat_baseline', '')} | {r.get('velocity_mae_expressive', '')} "
            f"| {r.get('velocity_r_expressive', '')} |")

    from datetime import datetime
    report = REPORT_TMPL.format(
        title=args.title,
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_pages=summary.get("n_pages", len(rows)),
        note_f1=summary.get("note_f1_mean", "-"),
        dyn_f1=summary.get("dyn_f1_mean", "-"),
        mae_flat=summary.get("velocity_mae_flat_baseline_mean", "-"),
        mae_exp=summary.get("velocity_mae_expressive_mean", "-"),
        r_exp=summary.get("velocity_r_expressive_mean", "-"),
        midi=summary.get("midi_exported", "-"),
        conclusion=build_conclusion(summary),
        rows="\n".join(row_lines),
    )
    (d / "report.md").write_text(report, encoding="utf-8")

    # 指标图:velocity MAE 平板 vs 表情(每页)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        pages = [r["page"] for r in rows]
        flat = [float(r["velocity_mae_flat_baseline"]) if r.get("velocity_mae_flat_baseline") not in ("", None) else 0
                for r in rows]
        exp = [float(r["velocity_mae_expressive"]) if r.get("velocity_mae_expressive") not in ("", None) else 0
               for r in rows]
        x = range(len(pages))
        plt.figure(figsize=(max(8, len(pages) * 1.2), 4))
        plt.bar([i - 0.2 for i in x], flat, width=0.4, label="平板 MIDI 基线(velocity=80)")
        plt.bar([i + 0.2 for i in x], exp, width=0.4, label="表情渲染(本项目)")
        plt.xticks(list(x), [p[:24] for p in pages], rotation=30, ha="right", fontsize=7)
        plt.ylabel("velocity MAE(越低越好)")
        plt.title("velocity 曲线误差:平板基线 vs 表情渲染")
        plt.legend()
        plt.tight_layout()
        plt.savefig(d / "report_chart.png", dpi=110)
        plt.close()
    except Exception as e:
        print(f"  [warn] 图表生成失败: {e}")

    print(f"报告已生成: {d / 'report.md'}")
    print(f"指标图: {d / 'report_chart.png'}")


if __name__ == "__main__":
    main()
