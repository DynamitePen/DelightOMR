"""build_dataset_v3.py — 构建物理隔离、全源配对、带自动脏数据隔离区的 dataset_v3。

核心设计:
1. 汇总本地全部 5 大配对语料 + 锁定外部评测集:
   - OpenScore-Lieder (.mxl)
   - ASAP Classical Piano (.musicxml)
   - kernscores (.krn -> music21 转标准 .musicxml)
   - classical-kern (.krn -> music21 转标准 .musicxml, 附带 reference-edition .pdf 引用)
   - DoReMi v1 (MusicXML + Verovio 精确 159 类框, 附带 Dorico 原图路径供跨引擎盲测)
   - eval_sources / eval_pool (严格钉死在 forever_test, 永不进入 train_pool)
2. 跨语料内容 SHA-256 去重 + 标准化 work_group 归组 (防止同曲跨库泄漏)。
3. 按 stratum (来源 × 体裁/作曲家) 分层做 75% train_pool / 25% forever_test 物理目录隔离。
4. 自动脏数据质检: 崩溃/空页/无音符/极端密集框/无有效条带/MusicXML 导出失败 -> quarantine/。
5. forever_test 绝对纯净: 零 _scan 增强副本、零 _szr 合成副本、SHA-256 写入 split_lock.json。
6. 为后续外部清洗 AI 提供标准 cleaning_interface/overrides.jsonl 接口与 README。

用法:
    python scripts/build_dataset_v3.py --out D:/omr_data/dataset_v3 --workers 12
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
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from omr.io import ascii_resource_dir, svg_str_to_gray  # noqa: E402
from omr.svg_truth import extract_annotations, load_classes159  # noqa: E402
from scripts.build_system_tiles_159 import (  # noqa: E402
    RARE_KEEP_CLASSES,
    SPANNING_CLASSES,
    _mild_scan_degrade,
    compute_system_tiles,
)

RARE_DYNAMICS = ["sfz", "rfz", "fz", "sf", "fp", "rf", "sfp", "sffz"]
_COMMON_DYN_TAG_RE = re.compile(
    r"(<dynamics\b[^>]*>\s*)<(p|pp|f|ff|mf|mp)\s*/>(\s*</dynamics>)",
    re.IGNORECASE,
)

NOTEHEAD_CLASSES = {
    "noteheadBlackOnLine", "noteheadBlackInSpace",
    "noteheadHalfOnLine", "noteheadHalfInSpace",
    "noteheadWholeOnLine", "noteheadWholeInSpace",
    "noteheadBlackOnLineSmall", "noteheadBlackInSpaceSmall",
    "noteheadHalfOnLineSmall", "noteheadHalfInSpaceSmall",
    "noteheadWholeOnLineSmall", "noteheadWholeInSpaceSmall",
}

PRIORITY = {
    "eval_pinned": 0,
    "doremi": 1,
    "asap": 2,
    "openscore": 3,
    "kern": 4,
    "ckern": 5,
}

# worker globals
_W_VDATA: str = ""
_W_CLASSES: list[str] = []
_W_OUT: str = ""
_W_SCAN_AUG_FRAC: float = 0.15
_W_MAX_PAGES: int = 3
_W_MAX_CLEAN_TILES: int = 6


def _init_worker(vdata: str, classes: list[str], out_dir: str, scan_aug_frac: float, max_pages: int, max_clean_tiles: int):
    global _W_VDATA, _W_CLASSES, _W_OUT, _W_SCAN_AUG_FRAC, _W_MAX_PAGES, _W_MAX_CLEAN_TILES
    _W_VDATA = vdata
    _W_CLASSES = classes
    _W_OUT = out_dir
    _W_SCAN_AUG_FRAC = scan_aug_frac
    _W_MAX_PAGES = max_pages
    _W_MAX_CLEAN_TILES = max_clean_tiles


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_fingerprint(kind: str, p: Path) -> str:
    """对内容做标准化 SHA-256 指纹 (忽略首尾空白差异与 CRLF/LF)。"""
    try:
        if kind == "mxl":
            xml = _extract_mxl_xml(p)
            if xml is not None:
                norm = re.sub(r"\s+", " ", xml.strip()).encode("utf-8", errors="ignore")
                return hashlib.sha256(norm).hexdigest()
        elif kind in ("krn", "xml", "musicxml"):
            raw = p.read_bytes().replace(b"\r\n", b"\n").strip()
            return hashlib.sha256(raw).hexdigest()
    except Exception:
        pass
    return _file_sha256(p)


def _extract_mxl_xml(mxl_path: Path) -> str | None:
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


def _enrich_rare_dynamics(xml_text: str, rng: random.Random, prob: float = 0.70) -> tuple[str, int]:
    replaced = 0

    def _repl(m):
        nonlocal replaced
        if rng.random() < prob:
            new_dyn = rng.choice(RARE_DYNAMICS)
            replaced += 1
            return f"{m.group(1)}<{new_dyn}/>{m.group(3)}"
        return m.group(0)

    return _COMMON_DYN_TAG_RE.sub(_repl, xml_text), replaced


def _make_tk(scale: int, font: str):
    import verovio
    tk = verovio.toolkit(False)
    tk.setResourcePath(_W_VDATA)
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


def _asap_work_group(rel_path: Path) -> str:
    """将 ASAP 的相对路径转为规范 work_group (避免所有文件同名 xml_score.musicxml)。"""
    parts = [p for p in rel_path.parent.parts]
    s = "_".join(parts)
    # 特判巴赫 BWV 846..869 -> wtc1fXX (与 kernscores / eval_pool 归同组)
    m = re.search(r"bwv[_\s-]*(\d{3,4})", s.lower())
    if m:
        bwv = int(m.group(1))
        if 846 <= bwv <= 869:
            return f"wtc1_{bwv - 845:02d}"
        if 870 <= bwv <= 893:
            return f"wtc2_{bwv - 869:02d}"
        return f"bwv_{bwv}"
    return "asap_" + _norm_key(s)


def _derive_work_group(source: str, path: Path, root: Path) -> str:
    stem_l = path.stem.lower()
    if source == "asap":
        return _asap_work_group(path.relative_to(root))
    if source == "openscore":
        rel = path.relative_to(root)
        return "os_" + _norm_key(str(rel.with_suffix("")))
    if source == "doremi":
        base = re.split(r"\s*-\s*(?:full score|01\b)", path.stem, maxsplit=1, flags=re.IGNORECASE)[0]
        return "dm_" + _norm_key(base)
    # kern / ckern / eval_pinned
    # 特判常见交叉语料曲目编号 (wtc / sonata / mazurka / prelude / chor / artfugue)
    m = re.match(r"wtc([12])[pf](\d{2})", stem_l)
    if m:
        return f"wtc{m.group(1)}_{int(m.group(2)):02d}"
    m = re.match(r"(artfugue|mazurka|prelude28|chor|sonata|quartet)[-_]?(\d+)(?:[-_](\d+))?", stem_l)
    if m:
        prefix, n1, n2 = m.group(1), int(m.group(2)), m.group(3)
        if prefix in ("sonata", "quartet") and n2 is not None:
            # 区分 haydn/mozart/beethoven 避免误并
            comp = ""
            rs = str(path.relative_to(root)).lower() if root in path.parents else ""
            for c in ("beethoven", "haydn", "mozart", "scarlatti", "chopin", "bach", "schubert", "hummel"):
                if c in rs:
                    comp = c + "_"
                    break
            return f"{comp}{prefix}{n1:02d}_{int(n2)}"
        return f"{prefix}_{n1:03d}" + (f"_{n2}" if n2 else "")
    return f"{source}_{_norm_key(path.stem)}"


def _match_doremi_images(xml_path: Path, dm_img_dir: Path, all_imgs: list[str]) -> list[str]:
    prefix = re.split(r"\s*-\s*(?:Full score|\d{2}_)", xml_path.stem, maxsplit=1)[0].strip()
    nk = _norm_key(prefix)
    matched = []
    for name in all_imgs:
        # e.g. "Alkan - Posement-001.png"
        stem_no_page = re.sub(r"-\d{3}$", "", Path(name).stem)
        if _norm_key(stem_no_page) == nk:
            matched.append(str((dm_img_dir / name).resolve()))
    return sorted(matched)


def _match_ckern_pdf(krn_path: Path, ckern_root: Path, pdf_by_stem: dict[str, str]) -> str | None:
    return pdf_by_stem.get(krn_path.stem.lower())


def _slice_page_tiles(
    gray: "cv2.typing.MatLike",
    boxes: list[tuple[int, float, float, float, float]],
    classes: list[str],
    cid_map: dict[str, int],
    spanning_cids: set[int],
    rare_cids: set[int],
):
    """对单页切出 Stage-2 重叠半谱行条带，返回 [(crop, kept_yolo_tuples, is_rare, si, ti)]。"""
    H, W = gray.shape
    staff_cid = cid_map["staff"]
    abs_boxes = []
    staff_boxes = []
    for cid, cx, cy, bw, bh in boxes:
        ax, ay, aw, ah = cx * W, cy * H, bw * W, bh * H
        x1, y1, x2, y2 = ax - aw * 0.5, ay - ah * 0.5, ax + aw * 0.5, ay + ah * 0.5
        abs_boxes.append((cid, x1, y1, x2, y2))
        if cid == staff_cid:
            staff_boxes.append((x1, y1, x2, y2))

    out = []
    for tx1, ty1, tx2, ty2, si, ti in compute_system_tiles(H, W, staff_boxes):
        tw, th = tx2 - tx1, ty2 - ty1
        kept = []
        is_rare = False
        for cid, x1, y1, x2, y2 in abs_boxes:
            ix1, iy1 = max(tx1, x1), max(ty1, y1)
            ix2, iy2 = min(tx2, x2), min(ty2, y2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            ow, oh = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
            iw, ih = ix2 - ix1, iy2 - iy1
            orig_area = ow * oh
            inter_area = iw * ih
            if cid in spanning_cids:
                if inter_area / orig_area < 0.40 and iw / ow < 0.40:
                    continue
                if iw < 6.0 or ih < 3.0:
                    continue
            else:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                if not (tx1 <= cx <= tx2 and ty1 <= cy <= ty2):
                    continue
                if inter_area / orig_area < 0.65:
                    continue
            ncx = (0.5 * (ix1 + ix2) - tx1) / tw
            ncy = (0.5 * (iy1 + iy2) - ty1) / th
            nw = iw / tw
            nh = ih / th
            kept.append((cid, ncx, ncy, nw, nh))
            if cid in rare_cids:
                is_rare = True
        if len(kept) < 5:
            continue
        out.append((gray[ty1:ty2, tx1:tx2], kept, is_rare, si, ti))
    return out


def _process_piece(task: dict) -> dict:
    piece_id = task["piece_id"]
    split = task["split"]  # "train_pool" | "forever_test"
    source = task["source"]
    kind = task["kind"]
    src = Path(task["src_path"])
    stratum = task["stratum"]
    work_group = task["work_group"]
    seed = task["seed"]
    rng = random.Random(seed)

    out_root = Path(_W_OUT)
    pdir = out_root / split / "pieces" / piece_id
    qdir = out_root / "quarantine" / "pieces" / piece_id

    cid_map = {c: i for i, c in enumerate(_W_CLASSES)}
    spanning_cids = {cid_map[c] for c in SPANNING_CLASSES if c in cid_map}
    rare_cids = {cid_map[c] for c in RARE_KEEP_CLASSES if c in cid_map}
    nh_cids = {cid_map[c] for c in NOTEHEAD_CLASSES if c in cid_map}

    def _quarantine(reason: str, detail: str = ""):
        if pdir.exists():
            shutil.rmtree(pdir, ignore_errors=True)
        return {
            "ok": False,
            "piece_id": piece_id,
            "source": source,
            "stratum": stratum,
            "work_group": work_group,
            "split_intended": split,
            "src_path": str(src),
            "reason": reason,
            "detail": detail[:240],
        }

    try:
        # 1. 读取/生成标准 MusicXML 文本
        mxml_text = None
        krn_text = None
        if kind == "mxl":
            mxml_text = _extract_mxl_xml(src)
            if not mxml_text:
                return _quarantine("mxl_unzip_fail")
            verovio_input = mxml_text
        elif kind in ("xml", "musicxml"):
            mxml_text = src.read_text(encoding="utf-8", errors="ignore")
            if not mxml_text.strip():
                return _quarantine("empty_musicxml")
            verovio_input = mxml_text
        else:
            # .krn: 用 music21 转标准 MusicXML, Verovio 原生加载 .krn
            krn_text = src.read_text(encoding="utf-8", errors="ignore")
            if not krn_text.strip():
                return _quarantine("empty_krn")
            verovio_input = krn_text
            try:
                import music21
                sc = music21.converter.parse(str(src))
                fd, tmp_xml = tempfile.mkstemp(suffix=".musicxml")
                os.close(fd)
                try:
                    sc.write("musicxml", fp=tmp_xml)
                    mxml_text = Path(tmp_xml).read_text(encoding="utf-8", errors="ignore")
                finally:
                    try:
                        os.unlink(tmp_xml)
                    except OSError:
                        pass
                if not mxml_text or "<score-" not in mxml_text:
                    return _quarantine("musicxml_export_fail", "missing <score- tag")
            except Exception as e:
                return _quarantine("musicxml_export_fail", f"{type(e).__name__}: {e}")

        # 2. Verovio 渲染
        font = "Leipzig" if rng.random() < 0.60 else "Bravura"
        scale = rng.randint(110, 120)
        tk = _make_tk(scale, font)
        if not tk.loadData(verovio_input):
            return _quarantine("verovio_load_fail")
        n_pages = tk.getPageCount()
        if n_pages <= 0:
            return _quarantine("zero_pages")
        mei = tk.getMEI()

        if n_pages <= _W_MAX_PAGES:
            page_idxs = list(range(1, n_pages + 1))
        else:
            page_idxs = [1] + sorted(rng.sample(range(2, n_pages + 1), _W_MAX_PAGES - 1))

        # 3. 逐页提取 SVG 精确框与 Stage-2 切片
        valid_pages = []
        rare_tiles = []
        common_tiles = []
        total_nh = 0
        max_density = 0
        cls_counts = Counter()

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
            if len(boxes) > 4500:
                return _quarantine("extreme_box_density", f"p{pno} boxes={len(boxes)}")
            max_density = max(max_density, len(boxes))
            nh_p = sum(1 for b in boxes if b[0] in nh_cids)
            total_nh += nh_p
            page_tiles = _slice_page_tiles(gray, boxes, _W_CLASSES, cid_map, spanning_cids, rare_cids)
            valid_pages.append((pno, gray, boxes))
            for crop, kept, is_rare, si, ti in page_tiles:
                rec = (pno, si, ti, crop, kept)
                if is_rare:
                    rare_tiles.append(rec)
                else:
                    common_tiles.append(rec)

        if not valid_pages:
            return _quarantine("no_valid_pages")
        if total_nh == 0:
            return _quarantine("zero_noteheads")
        if not rare_tiles and not common_tiles:
            return _quarantine("no_valid_tiles")

        # 控制每首保留的干净条带上限 (优先保留含稀有类条带)
        if len(rare_tiles) >= _W_MAX_CLEAN_TILES:
            rng.shuffle(rare_tiles)
            sel_tiles = rare_tiles[:_W_MAX_CLEAN_TILES]
        else:
            need = _W_MAX_CLEAN_TILES - len(rare_tiles)
            rng.shuffle(common_tiles)
            sel_tiles = rare_tiles + common_tiles[:need]

        # 4. 写入物理目录
        pages_dir = pdir / "pages"
        lbls_dir = pdir / "labels"
        tiles_dir = pdir / "tiles"
        tlbls_dir = pdir / "tile_labels"
        for d in (pages_dir, lbls_dir, tiles_dir, tlbls_dir):
            d.mkdir(parents=True, exist_ok=True)

        (pdir / "score.musicxml").write_text(mxml_text, encoding="utf-8")

        page_paths = []
        for pno, gray, boxes in valid_pages:
            ok, buf = cv2.imencode(".png", gray)
            if not ok:
                continue
            pp = pages_dir / f"p{pno:02d}.png"
            pp.write_bytes(buf.tobytes())
            lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
            (lbls_dir / f"p{pno:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
            page_paths.append(str(pp.resolve()))

        def _write_tile_lbl(stem_name: str, text_lines: list[str]):
            lp = tlbls_dir / f"{stem_name}.txt"
            lp.write_text("\n".join(text_lines), encoding="utf-8")
            dst = tiles_dir / f"{stem_name}.txt"
            if not dst.exists():
                try:
                    os.link(lp, dst)
                except OSError:
                    dst.write_bytes(lp.read_bytes())

        tile_paths = []
        scan_tile_count = 0
        for pno, si, ti, crop, kept in sel_tiles:
            ok, buf = cv2.imencode(".png", crop)
            if not ok:
                continue
            tstem = f"{piece_id}_p{pno:02d}_s{si}_t{ti}"
            tp = tiles_dir / f"{tstem}.png"
            tp.write_bytes(buf.tobytes())
            lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in kept]
            _write_tile_lbl(tstem, lines)
            tile_paths.append(str(tp.resolve()))
            for cid, *_ in kept:
                cls_counts[_W_CLASSES[cid]] += 1

            # 仅 train_pool 允许生成坐标不变轻微扫描副本!
            if split == "train_pool" and _W_SCAN_AUG_FRAC > 0.0 and rng.random() < _W_SCAN_AUG_FRAC:
                deg = _mild_scan_degrade(crop, rng)
                ok_s, buf_s = cv2.imencode(".png", deg)
                if ok_s:
                    tstem_s = f"{tstem}_scan"
                    tp_s = tiles_dir / f"{tstem_s}.png"
                    tp_s.write_bytes(buf_s.tobytes())
                    _write_tile_lbl(tstem_s, lines)
                    tile_paths.append(str(tp_s.resolve()))
                    scan_tile_count += 1

        # 仅 train_pool 且为 mxl/musicxml 且抽中 25% 时，额外生成 1 页稀有 s/z/r 合成副本
        szr_tile_count = 0
        if split == "train_pool" and kind in ("mxl", "musicxml", "xml") and rng.random() < 0.25:
            enr_xml, n_rep = _enrich_rare_dynamics(mxml_text, rng, prob=0.70)
            if n_rep > 0:
                tk2 = _make_tk(scale, font)
                if tk2.loadData(enr_xml) and tk2.getPageCount() > 0:
                    mei2 = tk2.getMEI()
                    svg2 = tk2.renderToSVG(1)
                    if svg2:
                        gray2 = svg_str_to_gray(svg2)
                        H2, W2 = gray2.shape
                        if W2 >= 400 and H2 >= 400:
                            boxes2, _ = extract_annotations(svg2, mei2, _W_CLASSES, W2, H2)
                            present2 = {_W_CLASSES[b[0]] for b in boxes2}
                            if 10 <= len(boxes2) <= 4500 and (present2 & {"dynamicS", "dynamicZ", "dynamicR"}):
                                t2_list = _slice_page_tiles(gray2, boxes2, _W_CLASSES, cid_map, spanning_cids, rare_cids)
                                # 仅保留真正含 s/z/r 的条带 (最多 2 张)
                                szr_cids = {cid_map[c] for c in ("dynamicS", "dynamicZ", "dynamicR") if c in cid_map}
                                szr_hits = [x for x in t2_list if any(k[0] in szr_cids for k in x[1])][:2]
                                for crop2, kept2, _ir, si2, ti2 in szr_hits:
                                    ok2, buf2 = cv2.imencode(".png", crop2)
                                    if ok2:
                                        tstem2 = f"{piece_id}_p01_s{si2}_t{ti2}_szr"
                                        tp2 = tiles_dir / f"{tstem2}.png"
                                        tp2.write_bytes(buf2.tobytes())
                                        lines2 = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in kept2]
                                        _write_tile_lbl(tstem2, lines2)
                                        tile_paths.append(str(tp2.resolve()))
                                        szr_tile_count += 1
                                        for cid, *_ in kept2:
                                            cls_counts[_W_CLASSES[cid]] += 1

        if not tile_paths:
            return _quarantine("no_valid_tiles", "after encoding")

        meta = {
            "piece_id": piece_id,
            "split": split,
            "source": source,
            "stratum": stratum,
            "work_group": work_group,
            "eval_pinned": bool(task.get("eval_pinned", False)),
            "src_path": str(src),
            "content_sha256": task["content_sha256"],
            "font": font,
            "scale": scale,
            "n_pages_total": n_pages,
            "n_pages_rendered": len(page_paths),
            "n_tiles_total": len(tile_paths),
            "n_tiles_clean": len(tile_paths) - scan_tile_count - szr_tile_count,
            "n_tiles_scan": scan_tile_count,
            "n_tiles_szr": szr_tile_count,
            "total_noteheads": total_nh,
            "max_page_boxes": max_density,
            "musicxml": str((pdir / "score.musicxml").resolve()),
            "pages": page_paths,
            "tiles": tile_paths,
            "quality_flags": [],
        }
        if task.get("external_pdf"):
            meta["external_pdf"] = task["external_pdf"]
        if task.get("doremi_images"):
            meta["doremi_images"] = task["doremi_images"]

        (pdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "meta": meta, "cls_counts": dict(cls_counts)}
    except Exception as e:
        return _quarantine(f"err:{type(e).__name__}", str(e))


def _collect_all_sources() -> tuple[list[dict], list[dict]]:
    """收集本地 5 大配对语料 + 钉死的 eval_sources/eval_pool，跨语料去重并归组 work_group。"""
    raw = []

    # 0. eval_pinned (eval_sources + eval_pool)
    for d in (ROOT / "data" / "eval_sources", ROOT / "data" / "eval_pool"):
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in (".xml", ".musicxml", ".krn"):
                    raw.append({
                        "source": "eval_pinned",
                        "kind": p.suffix.lower().lstrip("."),
                        "path": p,
                        "root": d,
                        "stratum": "eval_pinned",
                        "eval_pinned": True,
                    })

    # 1. DoReMi v1 (44 份完整 MusicXML + 关联 Dorico PNG)
    dm_root = ROOT / "data" / "DoReMi" / "DoReMi_v1"
    dm_xml_dir = dm_root / "MusicXML"
    dm_img_dir = dm_root / "Images"
    dm_imgs = sorted(p.name for p in dm_img_dir.glob("*.png") if not p.name.startswith(".")) if dm_img_dir.is_dir() else []
    if dm_xml_dir.is_dir():
        for p in sorted(dm_xml_dir.glob("*.xml")):
            if p.name.startswith("."):
                continue
            raw.append({
                "source": "doremi",
                "kind": "xml",
                "path": p,
                "root": dm_xml_dir,
                "stratum": "doremi",
                "doremi_images": _match_doremi_images(p, dm_img_dir, dm_imgs),
            })

    # 2. ASAP Classical Piano (.musicxml)
    asap_root = Path(rstr(DATA_ROOT / "asap-dataset-main"))
    if asap_root.is_dir():
        for p in sorted(asap_root.rglob("*.musicxml")):
            comp = p.relative_to(asap_root).parts[0]
            raw.append({
                "source": "asap",
                "kind": "musicxml",
                "path": p,
                "root": asap_root,
                "stratum": f"asap:{comp}",
            })

    # 3. OpenScore-Lieder (.mxl)
    os_root = ROOT / "data" / "corpus" / "OpenScore-Lieder" / "scores"
    if os_root.is_dir():
        for p in sorted(os_root.rglob("*.mxl")):
            raw.append({
                "source": "openscore",
                "kind": "mxl",
                "path": p,
                "root": os_root,
                "stratum": "openscore",
            })

    # 4. kernscores (.krn)
    ks_root = ROOT / "data" / "corpus" / "kernscores"
    if ks_root.is_dir():
        for p in sorted(ks_root.rglob("*.krn")):
            sub = p.relative_to(ks_root).parts[0] if len(p.relative_to(ks_root).parts) > 1 else "other"
            raw.append({
                "source": "kern",
                "kind": "krn",
                "path": p,
                "root": ks_root,
                "stratum": f"kern:{sub}",
            })

    # 5. classical-kern (.krn + 关联参考 PDF)
    ck_root = ROOT / "data" / "sources" / "classical-kern"
    pdf_by_stem = {p.stem.lower(): str(p.resolve()) for p in ck_root.rglob("*.pdf")} if ck_root.is_dir() else {}
    if ck_root.is_dir():
        for p in sorted(ck_root.rglob("*.krn")):
            sub = p.relative_to(ck_root).parts[0] if len(p.relative_to(ck_root).parts) > 1 else "other"
            raw.append({
                "source": "ckern",
                "kind": "krn",
                "path": p,
                "root": ck_root,
                "stratum": f"ckern:{sub}",
                "external_pdf": _match_ckern_pdf(p, ck_root, pdf_by_stem),
            })

    # 按优先级排序后做内容 SHA-256 去重 (合并跨语料元数据，如 dorico 原图或 pdf)
    raw.sort(key=lambda r: (PRIORITY[r["source"]], str(r["path"])))
    seen_sha: dict[str, dict] = {}
    unique = []
    dups = []

    for r in raw:
        sha = _content_fingerprint(r["kind"], r["path"])
        wg = _derive_work_group(r["source"], r["path"], r["root"])
        if sha in seen_sha:
            canon = seen_sha[sha]
            if not canon.get("external_pdf") and r.get("external_pdf"):
                canon["external_pdf"] = r["external_pdf"]
            if not canon.get("doremi_images") and r.get("doremi_images"):
                canon["doremi_images"] = r["doremi_images"]
            dups.append({
                "reason": "duplicate_content",
                "source": r["source"],
                "stratum": r["stratum"],
                "work_group": wg,
                "src_path": str(r["path"]),
                "duplicate_of": str(canon["path"]),
                "content_sha256": sha,
            })
            continue
        r["content_sha256"] = sha
        r["work_group"] = wg
        seen_sha[sha] = r
        unique.append(r)

    # 额外把 eval_pinned 的 work_group / 标准化文件指纹传染标记:
    # 只要同 work_group 含有 eval_pinned 曲目，该组一律钉死在 forever_test!
    pinned_wgs = {r["work_group"] for r in unique if r.get("eval_pinned")}
    # 额外基于名字关键字钉死 (防 eval_sources 变体泄漏)
    hard_eval_keys = {
        "mazurka50", "mazurka51", "mazurka52",
        "prelude2802", "prelude282", "artfugue", "bwv1080",
        "goldberg", "bwv988", "bartok", "mikrokosmos",
    }
    for r in unique:
        nk = _norm_key(r["path"].stem)
        if r["work_group"] in pinned_wgs or any(hk in nk for hk in hard_eval_keys):
            r["eval_pinned"] = True
            pinned_wgs.add(r["work_group"])

    # 分配短 ASCII piece_id
    counters = Counter()
    prefix_map = {
        "eval_pinned": "eval",
        "doremi": "dm",
        "asap": "asap",
        "openscore": "os",
        "kern": "krn",
        "ckern": "ckrn",
    }
    for r in unique:
        pfx = prefix_map[r["source"]]
        r["piece_id"] = f"{pfx}_{counters[pfx]:04d}"
        counters[pfx] += 1

    return unique, dups


def _assign_stratified_split(items: list[dict], test_frac: float, seed: int) -> None:
    """在 work_group 级按 stratum 分层划分 75% train_pool / 25% forever_test (eval_pinned 强制进 forever_test)。"""
    rng = random.Random(seed)
    # 以 work_group 为原子单元 (同 work_group 全部进同一侧)
    wg_to_items: dict[str, list[dict]] = defaultdict(list)
    for r in items:
        wg_to_items[r["work_group"]].append(r)

    wg_pinned: dict[str, bool] = {wg: any(x.get("eval_pinned") for x in xs) for wg, xs in wg_to_items.items()}
    # 以组内主 stratum (众数/第一条) 分层
    stratum_to_wgs: dict[str, list[str]] = defaultdict(list)
    for wg, xs in wg_to_items.items():
        st = xs[0]["stratum"]
        stratum_to_wgs[st].append(wg)

    for st, wgs in sorted(stratum_to_wgs.items()):
        total_pieces = sum(len(wg_to_items[wg]) for wg in wgs)
        target_test = max(1, round(total_pieces * test_frac)) if total_pieces >= 2 else 0
        pinned = [wg for wg in wgs if wg_pinned[wg]]
        free = [wg for wg in wgs if not wg_pinned[wg]]
        rng.shuffle(free)

        test_wgs = set(pinned)
        cur_test = sum(len(wg_to_items[wg]) for wg in test_wgs)
        for wg in free:
            if cur_test >= target_test:
                break
            test_wgs.add(wg)
            cur_test += len(wg_to_items[wg])

        for wg in wgs:
            split = "forever_test" if wg in test_wgs else "train_pool"
            for r in wg_to_items[wg]:
                r["split"] = split


def _sha256_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=rstr(DATA_ROOT / "dataset_v3"))
    ap.add_argument("--classes-file", default=rstr(DATA_ROOT / "classes159.txt"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-pages", type=int, default=3)
    ap.add_argument("--max-clean-tiles", type=int, default=6)
    ap.add_argument("--scan-aug-frac", type=float, default=0.0)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    for sub in (
        out / "train_pool" / "pieces",
        out / "forever_test" / "pieces",
        out / "quarantine",
        out / "cleaning_interface",
        out / "cycles",
    ):
        sub.mkdir(parents=True, exist_ok=True)

    classes = load_classes159(args.classes_file)
    assert len(classes) == 159, f"Expected 159 classes, got {len(classes)}"

    import verovio
    vdata = str(ascii_resource_dir(Path(verovio.__file__).parent / "data"))

    print("Step A: 收集 5 大本地配对语料 + eval_pinned 并跨语料去重...", flush=True)
    unique, dups = _collect_all_sources()
    _assign_stratified_split(unique, args.test_frac, args.seed)

    n_tr_plan = sum(1 for r in unique if r["split"] == "train_pool")
    n_te_plan = sum(1 for r in unique if r["split"] == "forever_test")
    print(f"  去重后唯一曲目: {len(unique)} 首 (重复剔除 {len(dups)} 条) | 计划划分 train_pool={n_tr_plan}, forever_test={n_te_plan}", flush=True)

    tasks = []
    for i, r in enumerate(unique):
        tasks.append({
            "piece_id": r["piece_id"],
            "split": r["split"],
            "source": r["source"],
            "kind": r["kind"],
            "src_path": str(r["path"]),
            "stratum": r["stratum"],
            "work_group": r["work_group"],
            "eval_pinned": bool(r.get("eval_pinned", False)),
            "content_sha256": r["content_sha256"],
            "external_pdf": r.get("external_pdf"),
            "doremi_images": r.get("doremi_images"),
            "seed": args.seed + i,
        })

    print(f"Step B: 并行渲染 + MusicXML 配对 + 质检隔离 (workers={args.workers})...", flush=True)
    metas = []
    quarantine_rows = list(dups)
    cls_counts = Counter()
    done = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(vdata, classes, str(out), args.scan_aug_frac, args.max_pages, args.max_clean_tiles),
    ) as ex:
        futs = [ex.submit(_process_piece, t) for t in tasks]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res.get("ok"):
                metas.append(res["meta"])
                for k, v in res["cls_counts"].items():
                    cls_counts[k] += v
            else:
                quarantine_rows.append(res)
            if done % 200 == 0 or done == len(tasks):
                elapsed = (time.time() - t0) / 60.0
                q_non_dup = len(quarantine_rows) - len(dups)
                print(
                    f"  [{done}/{len(tasks)}] ok={len(metas)} quarantined={q_non_dup} "
                    f"({elapsed:.1f} min, {done / max(elapsed, 1e-6):.1f} pieces/min)",
                    flush=True,
                )

    metas.sort(key=lambda m: m["piece_id"])
    train_metas = [m for m in metas if m["split"] == "train_pool"]
    test_metas = [m for m in metas if m["split"] == "forever_test"]

    # 写 classes.txt
    (out / "classes.txt").write_text("\n".join(classes), encoding="utf-8")

    # 写 manifest_master.jsonl
    mm_path = out / "manifest_master.jsonl"
    mm_path.write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in metas) + "\n",
        encoding="utf-8",
    )

    # 写 quarantine_report.jsonl
    qr_path = out / "quarantine" / "quarantine_report.jsonl"
    qr_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in quarantine_rows) + "\n",
        encoding="utf-8",
    )

    # 写 cleaning_interface/
    ov_path = out / "cleaning_interface" / "overrides.jsonl"
    if not ov_path.exists():
        ov_path.write_text("", encoding="utf-8")
    readme_text = """# External AI Data Cleaning Interface (`dataset_v3`)

本目录是提供给外部 AI 做数据清洗的**唯一标准接口**，保证永不破坏 75% `train_pool` / 25% `forever_test` 物理隔离。

## 文件说明
- 输入主索引: `../manifest_master.jsonl`（每行一首曲目，含 `piece_id`, `split`, `stratum`, `musicxml`, `pages`, `tiles`, `total_noteheads`, `max_page_boxes`, `doremi_images`, `external_pdf`）
- 自动初筛隔离区: `../quarantine/quarantine_report.jsonl`
- **清洗决策写入**: `overrides.jsonl`（每行一条 JSON）

## `overrides.jsonl` 格式
```json
{"piece_id": "krn_0123", "action": "quarantine", "reason": "overlapping lyrics / corrupted barlines", "reviewer": "cleaner-ai-v1"}
{"piece_id": "os_0456", "action": "drop", "reason": "empty first page", "reviewer": "cleaner-ai-v1"}
{"piece_id": "asap_0012", "action": "keep", "reason": "verified clean after manual review", "reviewer": "cleaner-ai-v1"}
```

## 生效方式
写入 `overrides.jsonl` 后，执行:
```powershell
python scripts/cycle_manager.py --apply-overrides
python scripts/cycle_manager.py --verify
```
系统会自动剔除被标记为 `drop`/`quarantine` 的曲目并重建当前训练/测试分片，且**严禁任何曲目跨越 75/25 边界**。
"""
    (out / "cleaning_interface" / "README.md").write_text(readme_text, encoding="utf-8")

    # 写 split_lock.json (SHA-256 锁定边界)
    train_ids = sorted(m["piece_id"] for m in train_metas)
    test_ids = sorted(m["piece_id"] for m in test_metas)
    train_wgs = sorted({m["work_group"] for m in train_metas})
    test_wgs = sorted({m["work_group"] for m in test_metas})
    overlap_wgs = sorted(set(train_wgs) & set(test_wgs))
    assert not overlap_wgs, f"FATAL: work_group overlap between train_pool and forever_test: {overlap_wgs[:5]}"

    lock = {
        "version": "dataset_v3",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "test_frac": args.test_frac,
        "train_pieces_count": len(train_ids),
        "test_pieces_count": len(test_ids),
        "train_ids_sha256": _sha256_obj(train_ids),
        "test_ids_sha256": _sha256_obj(test_ids),
        "train_wgs_sha256": _sha256_obj(train_wgs),
        "test_wgs_sha256": _sha256_obj(test_wgs),
        "manifest_master_sha256": _file_sha256(mm_path),
        "train_piece_ids": train_ids,
        "forever_test_piece_ids": test_ids,
    }
    (out / "split_lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")

    # 汇总统计
    stratum_stats = defaultdict(lambda: {"train_pieces": 0, "test_pieces": 0, "train_tiles": 0, "test_tiles": 0})
    for m in metas:
        st = m["stratum"]
        if m["split"] == "train_pool":
            stratum_stats[st]["train_pieces"] += 1
            stratum_stats[st]["train_tiles"] += m["n_tiles_total"]
        else:
            stratum_stats[st]["test_pieces"] += 1
            stratum_stats[st]["test_tiles"] += m["n_tiles_total"]

    q_reasons = Counter(q.get("reason", "unknown") for q in quarantine_rows)
    stats = {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "active_pieces": len(metas),
        "train_pieces": len(train_metas),
        "test_pieces": len(test_metas),
        "actual_test_piece_ratio": round(len(test_metas) / max(len(metas), 1), 4),
        "train_pages": sum(m["n_pages_rendered"] for m in train_metas),
        "test_pages": sum(m["n_pages_rendered"] for m in test_metas),
        "train_tiles": sum(m["n_tiles_total"] for m in train_metas),
        "train_tiles_scan": sum(m["n_tiles_scan"] for m in train_metas),
        "train_tiles_szr": sum(m["n_tiles_szr"] for m in train_metas),
        "test_tiles": sum(m["n_tiles_total"] for m in test_metas),
        "test_tiles_scan": sum(m["n_tiles_scan"] for m in test_metas),
        "test_tiles_szr": sum(m["n_tiles_szr"] for m in test_metas),
        "active_classes": len(cls_counts),
        "quarantined_total": len(quarantine_rows),
        "quarantine_reasons": dict(q_reasons.most_common()),
        "work_group_overlap": len(overlap_wgs),
        "strata": dict(sorted(stratum_stats.items())),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 注册到 data_registry.json
    from training.registry import register_dataset
    register_dataset(
        "dataset_v3",
        str(out),
        {
            "source": "ALL 5 paired corpora (OpenScore + ASAP + kernscores + classical-kern + DoReMi) + eval_pinned",
            "n_classes": 159,
            "train_pieces": stats["train_pieces"],
            "test_pieces": stats["test_pieces"],
            "train_tiles": stats["train_tiles"],
            "test_tiles": stats["test_tiles"],
            "active_classes": stats["active_classes"],
            "quarantined": stats["quarantined_total"],
            "note": "Physically isolated 75/25 work_group-level split; MusicXML paired for every piece; clean forever_test; cleaning_interface ready",
        },
    )

    print("\n=== dataset_v3 构建完成 ===", flush=True)
    print(json.dumps({k: v for k, v in stats.items() if k != "strata"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
