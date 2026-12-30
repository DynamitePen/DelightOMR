"""omr.evaluate — 评测协议:音符 F1 / 力度 F1 / hairpin / velocity MAE+相关系数(按页对齐真值)。"""
import argparse
import json
import re
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

from music21 import converter

import omr.expression as em
from omr.io import ensure_ascii, make_toolkit
from omr.recognize import run_audiveris

ONSET_TOL = 0.5  # 拍


def load_toolkit(src: Path):
    """加载符号源;拒载时 music21 归一化重载。返回 (tk, 实际加载路径)。"""
    tk = make_toolkit(0)
    src_ascii = ensure_ascii(src)
    if tk.loadFile(str(src_ascii)):
        return tk, src_ascii
    s = converter.parse(src)
    tmp = Path(tempfile.mkdtemp(prefix="mxl_norm_")) / f"{src.stem}.xml"
    try:
        s.write("musicxml", tmp)
    except Exception as e:
        raise RuntimeError(f"归一化导出失败({src.name}): {e}") from e
    if not tk.loadFile(str(tmp)):
        raise RuntimeError(f"Verovio 无法加载 {src.name}")
    return tk, tmp


def measure_page_map(tk) -> dict:
    """{measureNumber: pageNo}(经 Verovio getPageWithElement 反查)。"""
    mei = tk.getMEI()
    pairs = re.findall(r'<measure[^>]*xml:id="([^"]+)"[^>]*\bn="(\d+)"', mei)
    if not pairs:
        pairs = re.findall(r'<measure[^>]*\bn="(\d+)"[^>]*xml:id="([^"]+)"', mei)
        pairs = [(b, a) for a, b in pairs]
    out = {}
    for mid, n in pairs:
        try:
            out[int(n)] = tk.getPageWithElement(mid)
        except Exception:
            pass
    return out


def flat_from_source(src: Path, tk, loaded_src: Path):
    if loaded_src.suffix.lower() == ".krn":
        tmp = Path(tempfile.mkdtemp(prefix="krn2mxl_")) / f"{loaded_src.stem}.xml"
        try:
            tk.exportToMusicXMLFile(str(tmp))
            if tmp.is_file():
                return converter.parse(tmp).flatten()
        except Exception:
            pass
        # 回退:music21 原生 humdrum 解析
        return converter.parse(loaded_src, format="humdrum").flatten()
    return converter.parse(loaded_src).flatten()


def q(off: float) -> float:
    return round(off * 4) / 4


def notes_of(flat):
    out = []
    for n in flat.notes:
        if n.isRest:
            continue
        off = q(float(n.getOffsetInHierarchy(flat)))
        dur = round(float(n.quarterLength) * 4) / 4
        pitches = n.pitches if hasattr(n, "pitches") else [n.pitch]
        m = int(getattr(n, "measureNumber", 0) or 0)
        for p in pitches:
            out.append((p.midi if p else -1, off, dur, m))
    return out


def dynamics_of(flat):
    els = flat.getElementsByClass("Dynamic")
    if not els:
        els = flat.getElementsByClass("Dynamics")
    return [(q(float(d.getOffsetInHierarchy(flat))), str(d.value)) for d in els]


def wedges_of(flat):
    return [(q(float(w.getOffsetInHierarchy(flat))), w.__class__.__name__)
            for w in flat.getElementsByClass("DynamicWedge")]


def page_no_of(png: Path) -> int:
    m = re.search(r"-p(\d+)(?=\.png$)", png.name, re.I)
    return int(m.group(1)) if m else 1


def matched_note_pairs(truth, hyp):
    used = set()
    pairs = []
    for i, t in enumerate(truth):
        for j, h in enumerate(hyp):
            if j in used:
                continue
            if t[0] == h[0] and abs(t[1] - h[1]) <= ONSET_TOL:
                pairs.append((i, j))
                used.add(j)
                break
    return pairs


def f1(n_match, n_truth, n_hyp):
    p = n_match / n_hyp if n_hyp else 0.0
    r = n_match / n_truth if n_truth else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


def mae_and_r(a, b):
    n = len(a)
    if n == 0:
        return None, None
    mae = sum(abs(x - y) for x, y in zip(a, b)) / n
    ma = sum(a) / n
    mb = sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / n
    va = sum((x - ma) ** 2 for x in a) / n
    vb = sum((y - mb) ** 2 for y in b) / n
    r = cov / ((va * vb) ** 0.5) if va * vb > 0 else None
    return mae, r


def rank_corr(a, b):
    """Spearman 秩相关(相对刻度无关)。"""
    n = len(a)
    if n < 3:
        return None

    def ranks(x):
        order = sorted(range(n), key=lambda i: (x[i], i))
        r = [0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    return mae_and_r(ra, rb)[1]


def relative_dynamics_metrics(tp, hp, td, tw, pairs, tn):
    """演奏语义的"相对值"定量指标(前人不做的评测维度):

    - dir_consistency:相邻力度记号间,假设 velocity 的变化方向与真值一致的比例
      (只统计真值 |Δ|≥8 的"有效切换"——短时大幅切换在古典乐里本就少见);
    - hairpin_mono_rate:真值渐强/渐弱段内,假设 velocity 与段内时间序的秩相关
      方向一致(±>0.4)的比例;
    - large_jump_rate:相邻音符(≤1 拍)velocity 跳变 >24 的比例(真值 vs 假设);
    - spearman_r:matched 音符 velocity 的秩相关(与绝对刻度无关,正是"相对值")。
    """
    # matched 音符按 onset 排序
    mt = sorted(((tn[i][1], tp(tn[i][1])) for i, _j in pairs))
    mh = sorted(((tn[i][1], hp(tn[i][1])) for i, _j in pairs))
    tv = [v for _o, v in mt]
    hv = [v for _o, v in mh]
    spearman = rank_corr(tv, hv)

    # 相邻力度记号的方向一致性
    marks = [(o, em.velocity_of(v)) for o, v in sorted(td)]
    dir_total = dir_ok = 0
    for (o1, v1), (o2, v2) in zip(marks, marks[1:]):
        if abs(v2 - v1) < 8:
            continue
        dir_total += 1
        if (hp(o2) - hp(o1)) * (v2 - v1) > 0:
            dir_ok += 1
    dir_consistency = round(dir_ok / dir_total, 4) if dir_total else None

    # hairpin 段内单调一致率
    page_end = max((t[1] + t[2] for t in tn), default=0.0)
    onset_to_hv = {tn[i][1]: hp(tn[i][1]) for i, _j in pairs}
    mono_total = mono_ok = 0
    for o, name in sorted(tw):
        direction = +1 if ("cresc" in str(name).lower()
                           or str(name).startswith("Crescendo")) else -1
        end = page_end
        for o2, _v in sorted(td):
            if o2 > o + 0.5:
                end = o2
                break
        span = [(oo, vv) for oo, vv in sorted(onset_to_hv.items())
                if o - 0.25 <= oo <= end + 0.25]
        if len(span) < 3:
            continue
        mono_total += 1
        r = rank_corr([oo for oo, _ in span], [vv for _, vv in span])
        if r is not None and direction * r > 0.4:
            mono_ok += 1
    hairpin_mono_rate = round(mono_ok / mono_total, 4) if mono_total else None

    # 相邻音符大跳率(同口径)
    def jump_rate(seq):
        if len(seq) < 2:
            return None
        big = 0
        for i in range(len(seq) - 1):
            if seq[i + 1][0] - seq[i][0] <= 1.0 and abs(seq[i + 1][1] - seq[i][1]) > 24:
                big += 1
        return round(big / (len(seq) - 1), 4)

    return {
        "spearman_r": round(spearman, 3) if spearman is not None else None,
        "dir_consistency": dir_consistency,
        "hairpin_mono_rate": hairpin_mono_rate,
        "truth_large_jump_rate": jump_rate(mt),
        "hyp_large_jump_rate": jump_rate(mh),
    }


def compute_metrics(tn, td, tw, page_end, hyp_flat):
    """对给定真值(已按页裁剪)与假设流计算全部指标。"""
    hn = notes_of(hyp_flat)
    pairs = matched_note_pairs(tn, hn)
    note_f1 = f1(len(pairs), len(tn), len(hn))

    hd = dynamics_of(hyp_flat)
    dyn_hits = 0
    used_hd = set()
    for (to, tv) in td:
        for j, (ho, hv) in enumerate(hd):
            if j not in used_hd and tv == hv and abs(to - ho) <= ONSET_TOL:
                dyn_hits += 1
                used_hd.add(j)
                break
    dyn_f1 = f1(dyn_hits, len(td), len(hd))

    hw = wedges_of(hyp_flat)

    dyn_events = [(o, em.velocity_of(v)) for o, v in td]
    wedges_resolved = em.resolve_wedge_ends(
        [(o, page_end, 1 if name == "Crescendo" else -1) for o, name in tw],
        dyn_events, page_end)
    tp = em.velocity_profile(dyn_events, wedges_resolved, page_end)
    h_total = float(hyp_flat.highestTime)
    h_dyn = [(o, em.velocity_of(v)) for o, v in hd]
    h_wed = em.resolve_wedge_ends(
        [(o, h_total, 1 if name == "Crescendo" else -1) for o, name in hw],
        h_dyn, h_total)
    hp = em.velocity_profile(h_dyn, h_wed, h_total)

    tv_vals, hv_vals = [], []
    for i, j in pairs:
        tv_vals.append(tp(tn[i][1]))
        hv_vals.append(hp(hn[j][1]))
    mae, r = mae_and_r(tv_vals, hv_vals)
    flat_mae, _ = mae_and_r(tv_vals, [80] * len(tv_vals))

    rel = relative_dynamics_metrics(tp, hp, td, tw, pairs, tn)

    return {
        "_notes_hyp": len(hn),
        "note_f1": round(note_f1, 4),
        "dyn_truth": len(td), "dyn_hyp": len(hd), "dyn_f1": round(dyn_f1, 4),
        "hairpin_hyp": len(hw),
        "matched_notes": len(pairs),
        "velocity_mae_flat_baseline": round(flat_mae, 2) if flat_mae is not None else None,
        "velocity_mae_expressive": round(mae, 2) if mae is not None else None,
        "velocity_r_expressive": round(r, 3) if r is not None else None,
        "relative_dyn": rel,
    }


def align_shift(tn, hn, search=None):
    """最优拍移对齐:页面坐标 ≈ 整曲坐标 - shift。
    自动以 (hyp最小拍位 - truth最小拍位) 为中心搜索,兼容任意页码的长曲。
    返回使"音高相等且 |整曲onset+shift - 页面onset| ≤ tol"匹配数最大的 shift。"""
    if search is None:
        if tn and hn:
            center = int(round(min(h[1] for h in hn) - min(t[1] for t in tn)))
            # 搜索窗口覆盖 ±128 拍(步长 1 拍),并保底包含 0 附近
            cands = set(range(center - 96, center + 97, 2))
            cands.add(center)
            cands.update(range(-64, 65, 2))
            search = sorted(cands)
        else:
            search = range(-96, 289, 2)
    by_pitch = {}
    for j, (p, o, _d, _m) in enumerate(hn):
        by_pitch.setdefault(p, []).append((o, j))
    for lst in by_pitch.values():
        lst.sort()
    best_s, best_n = 0, -1
    for s in search:
        used = set()
        cnt = 0
        for (p, o, _d, _m) in tn:
            lst = by_pitch.get(p)
            if not lst:
                continue
            target = o + s
            lo = bisect_left(lst, (target - ONSET_TOL, -1))
            hi = bisect_right(lst, (target + ONSET_TOL, 10 ** 9))
            for (ho, j) in lst[lo:hi]:
                if j not in used:
                    used.add(j)
                    cnt += 1
                    break
        if cnt > best_n:
            best_n, best_s = cnt, s
    return best_s


_TRUTH_CACHE: dict = {}


def cached_truth(src: Path):
    """按源缓存:measure→page 图、全曲 notes/dynamics/wedges(整曲坐标)。

    同一个源的多页评测共享,避免每页重复 Verovio 加载与逐小节反查。
    """
    key = str(src.resolve())
    if key not in _TRUTH_CACHE:
        tk, loaded_src = load_toolkit(src)
        flat = flat_from_source(src, tk, loaded_src)
        mp = measure_page_map(tk)
        _TRUTH_CACHE[key] = (mp, notes_of(flat), dynamics_of(flat), wedges_of(flat))
    return _TRUTH_CACHE[key]


def metrics_with_hyp(src: Path, png: Path, hyp_flat):
    """对任意假设流(如大模型输出)计算全部指标;识别后端无关。"""
    page_no = page_no_of(png)
    measure_page, tn_all, dyn_all, wedge_all = cached_truth(src)

    page_measures = {m for m, pg in measure_page.items() if pg == page_no}
    if page_measures:
        tn = [t for t in tn_all if t[3] in page_measures]
        lo = min((t[1] for t in tn), default=0.0) - 1.0
        hi = max((t[1] + t[2] for t in tn), default=0.0) + 1.0
    else:
        tn = tn_all
        lo = -1e9
        hi = max((t[1] + t[2] for t in tn), default=0.0) + 1.0
    td = [d for d in dyn_all if lo <= d[0] <= hi]
    tw = [w for w in wedge_all if lo <= w[0] <= hi]
    page_end = hi

    # 拍移对齐:整曲真值 + shift 对齐到页面坐标(修小节号错位导致的 note_f1≈0)
    hn = notes_of(hyp_flat)
    shift = align_shift(tn, hn)
    if shift:
        tn = [(p, o + shift, d, m) for p, o, d, m in tn]
        td = [(o + shift, v) for o, v in td]
        tw = [(o + shift, n) for o, n in tw]
        page_end = max((t[1] + t[2] for t in tn), default=page_end) + 1.0

    m = compute_metrics(tn, td, tw, page_end, hyp_flat)
    m.update({
        "notes_truth": len(tn), "notes_hyp": m.pop("_notes_hyp"),
        "hairpin_truth": len(tw),
        "_truth_notes": tn, "_truth_dyn": td, "_truth_wedges": tw,
        "_page_end": page_end,
    })
    return m


def evaluate_page(src: Path, png: Path, cache: Path):
    page_no = page_no_of(png)
    mxl = run_audiveris(png, cache / png.stem / "mxl")
    if mxl is None:
        return {"image": png.name, "page": page_no, "error": "Audiveris 未产出 MusicXML"}
    m = metrics_with_hyp(src, png, converter.parse(mxl).flatten())
    m.update({"image": png.name, "page": page_no})
    return m


def pair_images(images_dir: Path, sources_dir: Path):
    sources = {p.stem: p for p in sources_dir.iterdir()
               if p.suffix.lower() in {".xml", ".krn", ".musicxml"}}
    pairs = []
    for png in sorted(images_dir.glob("*.png")):
        base = png.stem
        while "-p" in base and base.rsplit("-p", 1)[1].isdigit():
            base = base.rsplit("-p", 1)[0]
        if base in sources:
            pairs.append((sources[base], png))
        else:
            print(f"  [warn] 无符号源配对: {png.name}", file=sys.stderr)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/eval_set/clean60")
    ap.add_argument("--sources", default="data/eval_sources")
    ap.add_argument("--out", default="data/eval_results.json")
    ap.add_argument("--cache", default="data/eval_cache")
    ap.add_argument("--filter", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pairs = pair_images(Path(args.images), Path(args.sources))
    if args.filter:
        pairs = [(s, p) for s, p in pairs if args.filter in p.name]
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"评测对数: {len(pairs)}")

    results = []
    for i, (src, png) in enumerate(pairs, 1):
        t0 = time.time()
        print(f"[{i}/{len(pairs)}] {png.name}")
        try:
            r = evaluate_page(src, png, Path(args.cache))
        except Exception as e:
            r = {"image": png.name, "error": str(e)}
        r["secs"] = round(time.time() - t0, 1)
        results.append(r)
        print("   ", json.dumps({k: v for k, v in r.items() if k != "image"},
                                ensure_ascii=False))

    def mean(key):
        vals = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {
        "n_images": len(results),
        "note_f1_mean": mean("note_f1"),
        "dyn_f1_mean": mean("dyn_f1"),
        "velocity_mae_flat_baseline_mean": mean("velocity_mae_flat_baseline"),
        "velocity_mae_expressive_mean": mean("velocity_mae_expressive"),
        "velocity_r_expressive_mean": mean("velocity_r_expressive"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_image": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
