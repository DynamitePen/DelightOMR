"""scripts/clean_corpus.py — 严格清洗语料:坏 MusicXML 丢弃 + 去重 + 归一化为 MusicXML + manifest。

用法:
    python scripts/clean_corpus.py --input data/corpus/kernscores --out D:/omr_data/clean/kernscores
        --ext .krn
    python scripts/clean_corpus.py --input data/corpus/OpenScore-Lieder --out D:/omr_data/clean/lieder
        --ext .mxl

严格清洗规则:
    1. music21 能 parse(否则 = 坏,丢弃);
    2. 至少 1 个非休止音符(否则 = 空谱,丢弃);
    3. 归一化写出 MusicXML;
    4. 去重键 = (标题, 作曲家, 前 32 个音符 (midi,onset,dur) 的哈希);
    5. 写 manifest.json + 统计(总数/坏/重复/保留)。
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from music21 import converter


def safe_name(stem: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", stem).strip("_")
    return s[:80] or "score"


def parse_score(path: Path):
    """返回 (score, 错误) — 成功则 error=None。"""
    fmt = None
    if path.suffix.lower() == ".krn":
        fmt = "humdrum"
    try:
        if fmt:
            return converter.parse(path, format=fmt), None
        return converter.parse(path), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:120]}"


def note_fingerprint(flat, n=32):
    notes = []
    for el in flat.notes:
        if el.isRest:
            continue
        ps = el.pitches if hasattr(el, "pitches") else [el.pitch]
        for p in ps:
            try:
                notes.append((int(p.midi), round(float(el.offset) * 4),
                              round(float(el.duration.quarterLength) * 4)))
            except Exception:
                continue
        if len(notes) >= n:
            break
    notes.sort()
    return hashlib.md5(repr(notes).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext", default=".xml,.musicxml,.mxl,.krn")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    exts = {e.strip().lower() for e in args.ext.split(",") if e.strip()}
    inp = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in inp.rglob("*")
                   if p.is_file() and p.suffix.lower() in exts)
    n_total = n_broken = n_dupe = n_kept = n_non_staff = 0
    seen = {}
    manifest = []
    broken = []

    for p in files:
        n_total += 1
        score, err = parse_score(p)
        if score is None:
            n_broken += 1
            broken.append({"file": str(p), "error": err})
            continue
        flat = score.flatten()
        n_notes = len([x for x in flat.notes if not x.isRest])
        if n_notes == 0:
            n_broken += 1
            broken.append({"file": str(p), "error": "无音符"})
            continue
        title = (score.metadata.title or "").strip().lower()
        comp = (score.metadata.composer or "").strip().lower()
        fp = note_fingerprint(flat)
        key = (title, comp, fp)
        if key in seen:
            n_dupe += 1
            continue
        seen[key] = p.name
        ts = [t.ratioString for t in flat.getElementsByClass("TimeSignature")]
        ks = flat.getElementsByClass("KeySignature")
        key_name = (ks[0].name if getattr(ks[0], "name", None)
                    else f"{ks[0].sharps} sharps") if ks else None
        stem = safe_name(p.stem)
        out_path = out / f"{stem}.musicxml"
        # 防重名
        i = 2
        while out_path.exists():
            out_path = out / f"{stem}_{i}.musicxml"
            i += 1
        try:
            score.write("musicxml", out_path)
        except Exception as e:  # noqa: BLE001
            n_broken += 1
            broken.append({"file": str(p), "error": f"写失败: {str(e)[:100]}"})
            continue
        # 只保留五线谱:过滤 1/4/6 线谱(打击乐/素歌/吉他tab)
        try:
            xml_text = out_path.read_text(encoding="utf-8", errors="ignore")
            lines = [int(m) for m in re.findall(r"<staff-lines>(\d+)</staff-lines>", xml_text)]
            if "<staff-type>tab" in xml_text.lower() or any(l != 5 for l in lines):
                out_path.unlink()
                n_non_staff += 1
                continue
        except Exception:  # noqa: BLE001
            pass
        n_kept += 1
        manifest.append({
            "file": str(out_path.name), "source": str(p),
            "title": score.metadata.title or "", "composer": score.metadata.composer or "",
            "n_notes": n_notes, "time_signatures": ts, "key": key_name,
        })

    report = {
        "n_total": n_total, "n_broken": n_broken,
        "n_duplicate": n_dupe, "n_kept": n_kept,
        "n_non_staff": n_non_staff, "broken": broken,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rp = Path(args.report or (out / "clean_report.json"))
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"总数 {n_total} | 坏 {n_broken} | 重复 {n_dupe} | 保留 {n_kept}")
    print(f"manifest: {out / 'manifest.json'}")
    print(f"报告: {rp}")


if __name__ == "__main__":
    main()
