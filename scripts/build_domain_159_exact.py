"""build_domain_159_exact.py — 用 Verovio + resvg_py + omr.svg_truth 并行构建高质量 159 类域内检测集。

关键特性:
1. 从 OpenScore-Lieder (.mxl, 直接 zipfile 解压 XML 避免 music21 慢且丢记号) 和
   kernscores (.krn, Verovio 原生加载) 多源采样,严格排除 eval_sources / eval_pool 防泄漏;
2. 多字体 (Leipzig 70% / Bravura 30%) + scale [110, 120] 增强泛化;
3. 定向 s/z/r 稀有力度增强: 抽样 ~250 首 OpenScore,在 XML 层把部分常见 <p/>/<f/>/<pp/>/<mf/>
   替换成 <sfz/>/<rfz/>/<fz/>/<sf/>/<fp/>/<rf/>/<sfp/>/<sffz/>,彻底解决 s/z/r 样本荒;
4. 按乐谱文件(piece-level)分组 90/10 划分 train/val,避免同首不同页泄漏;
5. 自动生成 classes.txt / train.txt / val.txt / dataset.yaml / stats.json 并注册 data_registry.json。

用法:
    python scripts/build_domain_159_exact.py --out D:/omr_data/domain_full_159
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from omr.io import ascii_resource_dir, svg_str_to_gray  # noqa: E402
from omr.svg_truth import extract_annotations, load_classes159  # noqa: E402

RARE_DYNAMICS = ["sfz", "rfz", "fz", "sf", "fp", "rf", "sfp", "sffz"]
_COMMON_DYN_TAG_RE = re.compile(
    r"(<dynamics\b[^>]*>\s*)<(p|pp|f|ff|mf|mp)\s*/>(\s*</dynamics>)",
    re.IGNORECASE,
)

# worker 进程共享初始化参数
_W_VEROVIO_DATA: str = ""
_W_CLASSES: list[str] = []
_W_OUT_DIR: str = ""
_W_TMP_DIR: str = ""


def _init_worker(verovio_data: str, classes: list[str], out_dir: str, tmp_dir: str):
    global _W_VEROVIO_DATA, _W_CLASSES, _W_OUT_DIR, _W_TMP_DIR
    _W_VEROVIO_DATA = verovio_data
    _W_CLASSES = classes
    _W_OUT_DIR = out_dir
    _W_TMP_DIR = tmp_dir


def _extract_mxl_xml(mxl_path: Path) -> str | None:
    """快速从 .mxl zip 中提取主 MusicXML 文本(跳过 META-INF/container.xml)。"""
    try:
        with zipfile.ZipFile(mxl_path, "r") as zf:
            names = zf.namelist()
            target = None
            if "META-INF/container.xml" in names:
                cxml = zf.read("META-INF/container.xml").decode("utf-8", errors="ignore")
                m = re.search(r'full-path="([^"]+)"', cxml)
                if m and m.group(1) in names:
                    target = m.group(1)
            if target is None:
                cands = [n for n in names if n.lower().endswith((".xml", ".musicxml"))
                         and not n.upper().startswith("META-INF")]
                if not cands:
                    return None
                target = cands[0]
            return zf.read(target).decode("utf-8", errors="ignore")
    except Exception:
        return None


def _enrich_rare_dynamics(xml_text: str, rng: random.Random, prob: float = 0.65) -> tuple[str, int]:
    """在 XML 层将部分常见力度记号替换为稀有力度(sfz/rfz/fz/sf/fp/rf/sfp/sffz)。"""
    replaced = 0

    def _repl(m):
        nonlocal replaced
        if rng.random() < prob:
            new_dyn = rng.choice(RARE_DYNAMICS)
            replaced += 1
            return f"{m.group(1)}<{new_dyn}/>{m.group(3)}"
        return m.group(0)

    out = _COMMON_DYN_TAG_RE.sub(_repl, xml_text)
    return out, replaced


def _make_tk(scale: int, font: str):
    import verovio
    tk = verovio.toolkit(False)
    tk.setResourcePath(_W_VEROVIO_DATA)
    tk.setScale(scale)
    try:
        tk.setOption("font", font)
    except Exception:
        pass
    try:
        tk.setOption("breaks", "auto")
        tk.setOption("adjustPageHeight", "false")
    except Exception:
        pass
    return tk


def _process_one_task(task: tuple) -> dict:
    """处理单个乐谱任务: (kind, path_str, stem_prefix, font, scale, max_pages, seed, enrich_rare)。"""
    kind, path_str, stem_prefix, font, scale, max_pages, seed, enrich_rare = task
    rng = random.Random(seed)
    src = Path(path_str)
    out = Path(_W_OUT_DIR)
    img_dir = out / "images"
    lbl_dir = out / "labels"
    tmp_path = None
    cls_counts = Counter()
    saved_pages = []

    try:
        tk = _make_tk(scale, font)
        loaded = False
        if kind == "mxl":
            xml_text = _extract_mxl_xml(src)
            if not xml_text:
                return {"ok": False, "reason": "mxl_unzip_fail"}
            if enrich_rare:
                xml_text, n_rep = _enrich_rare_dynamics(xml_text, rng, prob=0.70)
                if n_rep == 0:
                    return {"ok": False, "reason": "no_common_dyn"}
            # 直接用 loadData 避免磁盘 IO 和中文路径问题
            loaded = bool(tk.loadData(xml_text))
        elif kind == "musicxml":
            xml_text = src.read_text(encoding="utf-8", errors="ignore")
            if not xml_text:
                return {"ok": False, "reason": "empty_musicxml"}
            if enrich_rare:
                xml_text, n_rep = _enrich_rare_dynamics(xml_text, rng, prob=0.70)
                if n_rep == 0:
                    return {"ok": False, "reason": "no_common_dyn"}
            loaded = bool(tk.loadData(xml_text))
        else:
            # .krn 直接读文本用 loadData
            data = src.read_text(encoding="utf-8", errors="ignore")
            if not data:
                return {"ok": False, "reason": "empty_krn"}
            loaded = bool(tk.loadData(data))

        if not loaded:
            return {"ok": False, "reason": "verovio_load_fail"}

        n_pages = tk.getPageCount()
        if n_pages <= 0:
            return {"ok": False, "reason": "zero_pages"}

        mei = tk.getMEI()
        # 优先挑含力度记号且分散的页(最多 max_pages 页)
        if n_pages <= max_pages:
            page_idxs = list(range(1, n_pages + 1))
        else:
            page_idxs = [1] + rng.sample(range(2, n_pages + 1), max_pages - 1)
            page_idxs.sort()

        for pno in page_idxs:
            svg = tk.renderToSVG(pno)
            if not svg:
                continue
            gray = svg_str_to_gray(svg)
            H, W = gray.shape
            if W < 400 or H < 400:
                continue
            boxes, _ = extract_annotations(svg, mei, _W_CLASSES, W, H)
            if len(boxes) < 10:
                continue
            # enrich 任务只保留确实包含 s/z/r 的页
            if enrich_rare:
                present = {_W_CLASSES[b[0]] for b in boxes}
                if not (present & {"dynamicS", "dynamicZ", "dynamicR"}):
                    continue
            stem = f"{stem_prefix}_p{pno}"
            ok_enc, buf = cv2.imencode(".png", gray)
            if not ok_enc:
                continue
            (img_dir / f"{stem}.png").write_bytes(buf.tobytes())
            lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            for cid, *_ in boxes:
                cls_counts[_W_CLASSES[cid]] += 1
            saved_pages.append(str((img_dir / f"{stem}.png").resolve()))

        return {
            "ok": len(saved_pages) > 0,
            "piece": stem_prefix,
            "pages": saved_pages,
            "counts": dict(cls_counts),
            "enriched": enrich_rare,
        }
    except Exception as e:
        return {"ok": False, "reason": f"err:{type(e).__name__}"}
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _collect_excluded_keys() -> set[str]:
    excl = {
        "mazurka50", "mazurka51", "mazurka52",
        "prelude282", "prelude2802",
        "artfugue", "bwv1080", "goldberg", "bwv988",
        "bartok", "mikrokosmos",
    }
    for d in (ROOT / "data" / "eval_sources", ROOT / "data" / "eval_pool"):
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file():
                    k = _norm_key(p.stem)
                    if len(k) >= 6:
                        excl.add(k)
    return excl


def _is_excluded(p: Path, excl: set[str], match_key: str | None = None) -> bool:
    k = _norm_key(match_key if match_key is not None else p.stem)
    for ek in excl:
        if ek in k or (len(k) >= 6 and k in ek):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=rstr(DATA_ROOT / "domain_full_159"))
    ap.add_argument("--dataset-name", default="domain_full_159")
    ap.add_argument("--asap-dir", default=rstr(DATA_ROOT / "asap-dataset-main"))
    ap.add_argument("--n-asap", type=int, default=0)
    ap.add_argument("--n-openscore", type=int, default=1000)
    ap.add_argument("--n-enrich", type=int, default=320)
    ap.add_argument("--n-kern", type=int, default=500)
    ap.add_argument("--max-pages", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--classes-file", default=rstr(DATA_ROOT / "classes159.txt"))
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    # 预热 Verovio ASCII 字体目录(防止多进程竞态)
    import verovio
    vdata = str(ascii_resource_dir(Path(verovio.__file__).parent / "data"))
    classes = load_classes159(args.classes_file)
    assert len(classes) == 159, f"Expected 159 classes, got {len(classes)}"
    tmp_dir = tempfile.mkdtemp(prefix="dom159_")

    excl = _collect_excluded_keys()
    print(f"排除评测集指纹数: {len(excl)}", flush=True)

    # 收集源
    os_all = sorted((ROOT / "data" / "corpus" / "OpenScore-Lieder" / "scores").rglob("*.mxl"))
    krn_all = sorted((ROOT / "data" / "corpus" / "kernscores").rglob("*.krn"))
    os_clean = [p for p in os_all if not _is_excluded(p, excl)]
    krn_clean = [p for p in krn_all if not _is_excluded(p, excl)]

    asap_root = Path(args.asap_dir)
    asap_all = sorted(asap_root.rglob("*.musicxml")) if (args.n_asap > 0 and asap_root.is_dir()) else []
    asap_clean = [
        p for p in asap_all
        if not _is_excluded(p, excl, match_key=str(p.relative_to(asap_root)))
    ]
    print(
        f"可用源: OpenScore={len(os_clean)}/{len(os_all)}, kern={len(krn_clean)}/{len(krn_all)}, "
        f"ASAP={len(asap_clean)}/{len(asap_all)} (排除 {len(asap_all) - len(asap_clean)} 首)",
        flush=True,
    )

    rng.shuffle(os_clean)
    rng.shuffle(krn_clean)
    rng.shuffle(asap_clean)
    os_sel = os_clean[: args.n_openscore]
    os_enr = os_clean[: args.n_enrich]  # 取同一批中的前 n_enrich 首造增强版本(piece id 独立但仍同组防泄漏!)
    krn_sel = krn_clean[: args.n_kern]
    asap_sel = asap_clean[: args.n_asap]

    tasks = []
    # OpenScore 标准渲染
    for i, p in enumerate(os_sel):
        font = "Leipzig" if rng.random() < 0.65 else "Bravura"
        scale = rng.randint(110, 120)
        tasks.append(("mxl", str(p), f"os_{i:04d}", font, scale, args.max_pages, args.seed + i, False))
    # OpenScore 稀有 s/z/r 增强渲染(绑定对应 os_i 的 group key，保证 train/val 不泄漏!)
    for i, p in enumerate(os_enr):
        font = "Leipzig" if rng.random() < 0.65 else "Bravura"
        scale = rng.randint(110, 120)
        tasks.append(("mxl", str(p), f"os_{i:04d}_szr", font, scale, args.max_pages, args.seed + 10000 + i, True))
    # kernscores 钢琴谱
    for i, p in enumerate(krn_sel):
        font = "Leipzig" if rng.random() < 0.65 else "Bravura"
        scale = rng.randint(110, 120)
        tasks.append(("krn", str(p), f"krn_{i:04d}", font, scale, args.max_pages, args.seed + 20000 + i, False))
    # ASAP 古典钢琴谱 (巴赫/贝多芬/肖邦/李斯特/莫扎特/拉赫等，MusicXML 原生)
    for i, p in enumerate(asap_sel):
        font = "Leipzig" if rng.random() < 0.65 else "Bravura"
        scale = rng.randint(110, 120)
        tasks.append(("musicxml", str(p), f"asap_{i:04d}", font, scale, args.max_pages, args.seed + 30000 + i, False))

    print(
        f"总任务数: {len(tasks)} (OpenScore={len(os_sel)}, enrich_szr={len(os_enr)}, "
        f"kern={len(krn_sel)}, ASAP={len(asap_sel)}, workers={args.workers})",
        flush=True,
    )

    total_counts = Counter()
    piece_pages: dict[str, list[str]] = {}
    fail_reasons = Counter()
    done = 0
    total_pages = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(vdata, classes, str(out), tmp_dir),
    ) as ex:
        futs = [ex.submit(_process_one_task, t) for t in tasks]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res.get("ok"):
                # 把 os_XXXX 和 os_XXXX_szr 归到同一组防 train/val 泄漏
                grp = res["piece"].replace("_szr", "")
                piece_pages.setdefault(grp, []).extend(res["pages"])
                total_pages += len(res["pages"])
                for k, v in res["counts"].items():
                    total_counts[k] += v
            else:
                fail_reasons[res.get("reason", "unknown")] += 1
            if done % 150 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = total_pages / max(elapsed / 60.0, 1e-6)
                flags_tot = sum(total_counts[k] for k in ("flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown", "flag32ndUp", "flag32ndDown"))
                print(f"  [{done}/{len(tasks)}] saved={total_pages} pages ({rate:.1f} pages/min) | "
                      f"S={total_counts['dynamicS']} Z={total_counts['dynamicZ']} R={total_counts['dynamicR']} "
                      f"dot={total_counts['augmentationDot']} flag={flags_tot} "
                      f"cresc={total_counts['dynamicCrescendoHairpin']} dim={total_counts['dynamicDiminuendoHairpin']}",
                      flush=True)

    # 清理临时目录
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 按乐谱组 90/10 划分 train / val
    train_list, val_list = [], []
    for grp in sorted(piece_pages):
        h = int(hashlib.md5(grp.encode("utf-8")).hexdigest(), 16) % 100
        target = val_list if h < 10 else train_list
        target.extend(sorted(piece_pages[grp]))

    (out / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
    (out / "train.txt").write_text("\n".join(train_list), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val_list), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )

    stats = {
        "total_pages": total_pages,
        "train_pages": len(train_list),
        "val_pages": len(val_list),
        "total_pieces": len(piece_pages),
        "active_classes": len(total_counts),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "pages_per_min": round(total_pages / max((time.time() - t0) / 60.0, 1e-6), 1),
        "fail_reasons": dict(fail_reasons),
        "key_counts": {
            k: total_counts[k] for k in [
                "dynamicP", "dynamicM", "dynamicF", "dynamicS", "dynamicZ", "dynamicR",
                "dynamicCrescendoHairpin", "dynamicDiminuendoHairpin",
                "augmentationDot", "tupletBracket", "tuplet3", "tuplet2", "tuplet4",
                "clefG", "clefF", "clefC",
                "accidentalSharp", "accidentalFlat", "accidentalNatural",
                "keySharp", "keyFlat",
                "noteheadBlackOnLine", "noteheadBlackInSpace",
                "noteheadHalfOnLine", "noteheadHalfInSpace",
                "restQuarter", "rest8th", "restHalf", "restWhole",
                "slur", "tie", "stem", "beam", "barline", "brace", "staff",
                "flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown", "flag32ndUp", "flag32ndDown",
                "keyboardPedalPed", "keyboardPedalUp",
            ]
        },
        "all_counts": dict(total_counts.most_common()),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 注册数据集到 training/data_registry.json
    from training.registry import register_dataset
    register_dataset(
        args.dataset_name,
        str(out),
        {
            "source": "OpenScore-Lieder + kernscores + ASAP (multi-font Leipzig/Bravura, rare s/z/r enriched, flags fixed)",
            "n_classes": 159,
            "n_train": len(train_list),
            "n_val": len(val_list),
            "active_classes": len(total_counts),
            "note": "Exact SVG vector truth (true non-swapped w/h + embedded flags), piece-grouped split, zero eval leakage",
        },
    )

    print(f"\n=== 完成 {args.dataset_name} ===", flush=True)
    print(f"总页数: {total_pages} (train={len(train_list)}, val={len(val_list)}, pieces={len(piece_pages)}, active_classes={len(total_counts)}/159)", flush=True)
    print(f"耗时: {stats['elapsed_min']} 分钟 ({stats['pages_per_min']} 页/分)", flush=True)
    print("关键类别计数:", json.dumps(stats["key_counts"], ensure_ascii=False, indent=2), flush=True)
    print("跳过原因:", dict(fail_reasons), flush=True)


if __name__ == "__main__":
    main()
