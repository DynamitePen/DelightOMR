"""筛选含真值渐强渐弱的页面(hairpin_mono_rate 等 ODF 子指标的数据子集)。

用法:
    python scripts/hairpin_subset.py --pool data/pipeline_pool6 --sources data/eval_pool
        --out data/hairpin_subset.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.evaluate import metrics_with_hyp, cached_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/pipeline_pool6")
    ap.add_argument("--sources", default="data/eval_pool")
    ap.add_argument("--out", default="data/hairpin_subset.json")
    args = ap.parse_args()

    pool = Path(args.pool)
    sources = {p.stem: p for p in Path(args.sources).iterdir()
               if p.suffix.lower() in {".xml", ".krn", ".musicxml"}}

    mxl_files = sorted(m for m in pool.rglob("*.mxl") if m.parent.name == "mxl")
    rows = []
    for mxl in mxl_files:
        stem = mxl.stem
        src_stem = mxl.parents[3].name
        png = mxl.parents[3] / "png" / f"{stem}.png"
        src = sources.get(src_stem)
        if src is None or not png.is_file():
            continue
        try:
            m = metrics_with_hyp(src, png, converter.parse(mxl).flatten())
        except Exception:
            continue
        rel = m.get("relative_dyn") or {}
        mono = rel.get("hairpin_mono_rate")
        if mono is not None:
            rows.append({"page": stem, "hairpin_truth": m.get("hairpin_truth"),
                         "dyn_truth": m.get("dyn_truth"),
                         "hairpin_mono_rate": mono})
            print(f"  {stem}: hairpin_truth={m.get('hairpin_truth')} "
                  f"mono_rate={mono}", flush=True)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"\n有 hairpin 段数据的页面: {len(rows)} → {args.out}")


if __name__ == "__main__":
    main()
