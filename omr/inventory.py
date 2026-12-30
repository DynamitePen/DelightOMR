"""omr.inventory — 识别结果的全量音乐信息清单 + 电子乐谱预览。"""
import json
from collections import Counter
from pathlib import Path

from music21 import converter

from omr.io import load_verovio_data, make_toolkit, svg_to_png


def inventory(mxl_path: Path) -> dict:
    """统计识别出的全部音乐信息(音符/休止/力度/hairpin/tempo/拍号/调号/发音法/连音/踏板)。"""
    score = converter.parse(mxl_path)
    flat = score.flatten()
    dyns = flat.getElementsByClass("Dynamic") or flat.getElementsByClass("Dynamics")
    wedges = flat.getElementsByClass("DynamicWedge")
    mms = flat.getElementsByClass("MetronomeMark")
    ts = flat.getElementsByClass("TimeSignature")
    ks = flat.getElementsByClass("KeySignature")
    arts = Counter()
    slurs = 0
    for n in flat.notes:
        for a in n.articulations:
            arts[a.name] += 1
        try:
            if n.getSpannerSites("Slur"):
                slurs += 1
        except Exception:
            pass
    pedal = [t for t in flat.getElementsByClass("TextExpression")
             if "ped" in (t.content or "").lower()]
    # 结构字段(ECV-O):延音线/连音/谱号/大谱表分组——MIDI 表达不了,存这里
    ties = 0
    for n in flat.notes:
        try:
            if n.getSpannerSites("Tie"):
                ties += 1
        except Exception:
            pass
    tuplets = 0
    for n in flat.notes:
        try:
            if n.tuplets:
                tuplets += 1
        except Exception:
            pass
    clefs = [str(c) for c in flat.getElementsByClass("Clef")]
    part_groups = []
    for cls_name in ("StaffGroup", "PartGroup", "PartGroupNote"):
        for sg in score.recurse().getElementsByClass(cls_name) or []:
            try:
                part_groups.append({"name": sg.name, "symbol": getattr(sg, "symbol", None),
                                    "instruments": list(sg.getInstrumentNames())})
            except Exception:
                pass
    structure = {
        "ties": ties,
        "tuplets": tuplets,
        "slurs": slurs,
        "clefs": clefs,
        "part_groups": part_groups,      # 大谱表/乐器分组
        "key_signatures": [
            k.name if hasattr(k, "name") else f"{k.sharps} sharps"
            for k in ks
        ],
        "time_signatures": [t.ratioString for t in ts],
    }
    return {
        "source_mxl": mxl_path.name,
        "instruments": [p.partName for p in score.parts],
        "measures": len(list(score.parts[0].getElementsByClass("Measure")))
                    if score.parts else 0,
        "notes": len([n for n in flat.notes if not n.isRest]),
        "rests": len([n for n in flat.notes if n.isRest]),
        "dynamics": Counter(d.value for d in dyns),
        "hairpins": len(wedges),
        "hairpin_directions": Counter(
            "crescendo" if w.__class__.__name__ == "Crescendo" else "diminuendo"
            for w in wedges),
        "tempo_marks": [f"{mm.number}BPM" if mm.number else mm.text for mm in mms],
        "time_signatures": [t.ratioString for t in ts],
        "key_signatures": [
            k.name if hasattr(k, "name") else f"{k.sharps} sharps"
            for k in ks
        ],
        "articulations": dict(arts),
        "slurred_notes": slurs,
        "pedal_marks_detected": len(pedal),
        "structure": structure,   # 结构层(大谱表/延音线/连音/谱号/调号变化)
    }


def preview(mxl_path: Path, out_dir: Path, scale: int = 60) -> dict:
    """把 MusicXML 渲染成电子乐谱 SVG/PNG(证明存储可还原为电子乐谱)。"""
    tk = make_toolkit(scale)
    if not load_verovio_data(tk, mxl_path):
        return {"error": "Verovio 无法渲染该 MusicXML"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_paths, png_paths = [], []
    for page in range(1, tk.getPageCount() + 1):
        svg = out_dir / f"preview-p{page}.svg"
        svg.write_text(tk.renderToSVG(page), encoding="utf-8")
        svg_paths.append(str(svg))
        png = out_dir / f"preview-p{page}.png"
        if svg_to_png(svg, png):
            png_paths.append(str(png))
    return {"svg": svg_paths, "png": png_paths}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mxl", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mxl = Path(args.mxl)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = inventory(mxl)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    prev = preview(mxl, out)
    print(json.dumps({"manifest": manifest, "preview": prev},
                     ensure_ascii=False, indent=2))
