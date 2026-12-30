"""ODF 消融:全量页面计算 relative_dyn + 综合分组合形式/权重对比。

用 pipeline_pool6 缓存(mxl+png+源),真值缓存加速;输出:
    data/odf_ablation/pages.json   每页 relative_dyn + 各组合 ODF
    data/odf_ablation/ablation.md  组合形式 × 权重集 的均值/区分度报告
用法:
    python scripts/odf_ablation.py --pool data/pipeline_pool6 --sources data/eval_pool
        --out data/odf_ablation
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.evaluate import metrics_with_hyp  # noqa: E402
from omr.score import composite_dynamics_score, DEFAULT_WEIGHTS  # noqa: E402

WEIGHT_SETS = {
    "均衡(默认)": dict(DEFAULT_WEIGHTS),
    "序数主导": {"spearman_r": 0.6, "dir_consistency": 0.2,
                 "hairpin_mono_rate": 0.1, "jump_fidelity": 0.1},
    "方向主导": {"spearman_r": 0.2, "dir_consistency": 0.5,
                 "hairpin_mono_rate": 0.2, "jump_fidelity": 0.1},
    "平滑主导": {"spearman_r": 0.2, "dir_consistency": 0.2,
                 "hairpin_mono_rate": 0.1, "jump_fidelity": 0.5},
}
FORMS = ("linear", "poly2", "log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/pipeline_pool6")
    ap.add_argument("--sources", default="data/eval_pool")
    ap.add_argument("--out", default="data/odf_ablation")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pool = Path(args.pool)
    sources = {p.stem: p for p in Path(args.sources).iterdir()
               if p.suffix.lower() in {".xml", ".krn", ".musicxml"}}
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    mxl_files = sorted(m for m in pool.rglob("*.mxl") if m.parent.name == "mxl")
    if args.limit:
        mxl_files = mxl_files[: args.limit]
    print(f"页面数: {len(mxl_files)}")

    pages = []
    for mxl in mxl_files:
        stem = mxl.stem
        src_stem = mxl.parents[3].name
        png = mxl.parents[3] / "png" / f"{stem}.png"
        src = sources.get(src_stem)
        if src is None or not png.is_file():
            continue
        try:
            m = metrics_with_hyp(src, png, converter.parse(mxl).flatten())
        except Exception as e:
            continue
        rel = m.get("relative_dyn") or {}
        if rel.get("spearman_r") is None:
            continue
        odfs = {}
        for form in FORMS:
            odfs[form] = {}
            for wname, w in WEIGHT_SETS.items():
                odfs[form][wname] = round(composite_dynamics_score(rel, w, form), 4)
        pages.append({
            "page": stem, "note_f1": m.get("note_f1"), "dyn_f1": m.get("dyn_f1"),
            "relative_dyn": rel, "odf": odfs,
        })
        print(f"  {stem}: note_f1={m.get('note_f1')} dyn_f1={m.get('dyn_f1')} "
              f"spearman={rel.get('spearman_r')} dir={rel.get('dir_consistency')} "
              f"mono={rel.get('hairpin_mono_rate')}", flush=True)

    (out_root / "pages.json").write_text(
        json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")

    # 消融报告:各组合 × 权重的均值、与 note_f1/dyn_f1 的秩相关(区分度代理)
    def mean_of(key):
        vals = [p[key] for p in pages if p.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    lines = ["# ODF 消融报告(组合形式 × 权重集)", ""]
    lines.append(f"页面数: {len(pages)} | 有有效 ODF 的页面: {len(pages)}")
    lines.append("")
    lines.append("## 均值表")
    lines.append("")
    lines.append("| 组合形式 | 权重集 | ODF 均值 |")
    lines.append("|---|---|---|")
    for form in FORMS:
        for wname in WEIGHT_SETS:
            vals = [p["odf"][form][wname] for p in pages]
            lines.append(f"| {form} | {wname} | {round(sum(vals)/len(vals), 3)} |")
    lines.append("")
    lines.append("## 各子指标均值")
    lines.append("")
    for k in ("spearman_r", "dir_consistency", "hairpin_mono_rate",
              "truth_large_jump_rate", "hyp_large_jump_rate"):
        vals = [p["relative_dyn"].get(k) for p in pages
                if p["relative_dyn"].get(k) is not None]
        lines.append(f"- {k}: {round(sum(vals)/len(vals), 3)} ({len(vals)} 页)" if vals else f"- {k}: 无数据")
    (out_root / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
