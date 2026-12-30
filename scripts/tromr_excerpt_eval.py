"""TrOMR 公平对比:小节范围摘录(verovio select → 窄系统图 → TrOMR)。

TrOMR 位置编码上限 641 步(≈128×1280 输入);整页/整系统太宽(1:15 高宽比 vs
训练域 1:6.9)。公平做法:选小节范围 1-4/5-8 → 渲染成窄系统 → TrOMR 整段识别,
真值直接按小节范围过滤(无需页码/拍移对齐)。

用法:
    python scripts/tromr_excerpt_eval.py --sources data/eval_sources --filter accidental
        --out data/tromr_excerpt_eval --ranges 1-4,5-8
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.io import make_toolkit, ensure_ascii, svg_to_png, find_browser  # noqa: E402
from omr.evaluate import notes_of, matched_note_pairs, f1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TROMR_PY = ROOT / "tools" / "tromr_venv" / "Scripts" / "python.exe"
MAIN_PY = ROOT / ".venv" / "Scripts" / "python.exe"
EDGE = ROOT / "tools" / "msedge" / "msedge.exe"
if not EDGE.is_file():
    EDGE = None  # 回退系统 Edge


def render_excerpt_png(tk, measures, out_png, scale=40):
    """select 小节范围 → SVG → PNG → 按墨迹裁剪(去掉 A4 空页边)。"""
    if not tk.select({"measureRange": f"{measures[0]}-{measures[-1]}"}):
        return False
    svg = tk.renderToSVG(1)
    tmp = Path(tempfile.mkdtemp(prefix="excerpt_"))
    svg_file = tmp / "e.svg"
    svg_file.write_text(svg, encoding="utf-8")
    browser = find_browser()
    ok = browser is not None and svg_to_png(svg_file, Path(out_png), browser)
    if not (ok and Path(out_png).is_file()):
        return False
    # 按墨迹段裁剪主内容(去掉 A4 空页边与页脚;TrOMR 按高度缩放,页脚会毁掉宽度)
    import cv2
    import numpy as np
    from omr.io import imread_gray
    img = imread_gray(Path(out_png))
    rows = (img < 128).sum(axis=1)
    in_seg = rows > 5
    segs, start = [], None
    for i, v in enumerate(in_seg):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(rows)))
    if not segs:
        return False
    # 相邻段间隙 ≤100px 归组,取墨迹最多的组
    groups, cur = [], [segs[0]]
    for s in segs[1:]:
        if s[0] - cur[-1][1] <= 100:
            cur.append(s)
        else:
            groups.append(cur)
            cur = [s]
    groups.append(cur)
    best = max(groups, key=lambda g: sum((img[a:b] < 128).sum() for a, b in g))
    pad = 30
    y0 = max(0, best[0][0] - pad)
    y1 = min(img.shape[0], best[-1][1] + pad)
    ys, xs = np.where(img[y0:y1] < 128)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img.shape[1], int(xs.max()) + pad)
    crop = img[y0:y1, x0:x1]
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_png), crop)
    return True


def truth_notes_range(flat, measures):
    return [t for t in notes_of(flat) if t[3] in measures]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/eval_sources")
    ap.add_argument("--filter", default="accident")
    ap.add_argument("--out", default="data/tromr_excerpt_eval")
    ap.add_argument("--ranges", default="1-4,5-8")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ranges = [tuple(int(x) for x in r.split("-")) for r in args.ranges.split(",")]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="tromr_excerpt_"))

    srcs = [p for p in sorted(Path(args.sources).glob("*.xml"))
            if args.filter in p.name]
    if args.limit:
        srcs = srcs[: args.limit]
    print(f"源数: {len(srcs)} | 范围: {ranges}")

    rows = []
    for src in srcs:
        tk = make_toolkit(0)
        if not tk.loadFile(str(ensure_ascii(src))):
            continue
        flat = converter.parse(src).flatten()
        score = converter.parse(src)
        part_measures = score.parts[0].getElementsByClass("Measure")
        n_measures = len(part_measures) or max(
            (t[3] for t in notes_of(flat)), default=0)
        for lo, hi in ranges:
            hi = min(hi, n_measures)
            if hi - lo < 1:
                continue
            stem = f"{src.stem}_m{lo}-{hi}"
            png = tmp / f"{stem}.png"
            if not render_excerpt_png(tk, range(lo, hi + 1), png):
                print(f"  {stem}: 渲染失败")
                continue
            row = {"page": stem, "measures": f"{lo}-{hi}"}
            # TrOMR
            try:
                streams = tmp / f"{stem}.json"
                env = dict(__import__("os").environ)
                env["PYTHONIOENCODING"] = "utf-8"
                r = subprocess.run(
                    [str(TROMR_PY), str(ROOT / "scripts" / "_tromr_predict.py"),
                     str(png), str(streams)],
                    env=env, capture_output=True, timeout=600)
                mxl = tmp / f"{stem}.mxl"
                if streams.is_file():
                    subprocess.run(
                        [str(MAIN_PY), str(ROOT / "scripts" / "tromr_to_mxl.py"),
                         "--streams", str(streams), "--out", str(mxl)],
                        capture_output=True, timeout=600)
                if mxl.is_file():
                    hyp = converter.parse(mxl).flatten()
                    hyp_notes = notes_of(hyp)
                    tn = truth_notes_range(flat, set(range(lo, hi + 1)))
                    # 摘录内 onset 归零对齐
                    base = min((t[1] for t in tn), default=0.0)
                    tn = [(p, o - base, d, m) for p, o, d, m in tn]
                    hp = min((t[1] for t in hyp_notes), default=0.0)
                    hn = [(p, o - hp, d, m) for p, o, d, m in hyp_notes]
                    f1v = f1(len(matched_note_pairs(tn, hn)), len(tn), len(hn))
                    row.update({"tromr_excerpt_f1": round(f1v, 4),
                                "tromr_notes": len(hn), "truth_notes": len(tn)})
                    print(f"  {stem}: TrOMR note_f1={f1v:.3f} "
                          f"(hyp {len(hn)} / truth {len(tn)})", flush=True)
                else:
                    row["tromr_error"] = "推理失败"
            except Exception as e:
                row["tromr_error"] = str(e)
                print(f"  {stem}: [err] {e}")
            rows.append(row)
        tk = make_toolkit(0)  # 每源新建,避免 select 状态残留

    vals = [r["tromr_excerpt_f1"] for r in rows if "tromr_excerpt_f1" in r]
    summary = {"n_excerpts": len(rows),
               "tromr_excerpt_f1_mean": round(sum(vals) / len(vals), 4) if vals else None}
    (out_root / "summary.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with (out_root / "report.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["page", "measures", "tromr_excerpt_f1", "tromr_notes",
                  "truth_notes", "tromr_error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
