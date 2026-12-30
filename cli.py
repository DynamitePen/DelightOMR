"""OMR 项目单一入口 CLI: VisualListen 乐谱 → 标准 MusicXML + manifest.json + 表情 MIDI。

用法:
    python cli.py doctor                             # 环境与便携栈自检（无 Audiveris / 浏览器依赖）
    python cli.py recognize 谱面.pdf                 # PDF(自动矢量双通道) 或图片 → MusicXML + MIDI
    python cli.py recognize ./scans/ --out out/      # 批量(目录)
    python cli.py render ./sources                   # 渲染纯净高清评测集图像
    python cli.py eval                               # 冻结评测集指标
    python cli.py serve                              # Web 工作台
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_STAGE1_PT = ROOT / "data" / "runs" / "visuallisten_full159_best.pt"
DEFAULT_STAGE2_PT = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"}


def check(ok: bool, name: str, detail: str = "") -> bool:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def cmd_doctor(_args):
    print("== VisualListen 环境自检（纯便携栈，零 Audiveris / 零浏览器依赖）==\n")
    ok = True
    ok &= check(PYTHON.is_file(), "venv Python", str(PYTHON))
    for mod in ("music21", "verovio", "resvg_py", "pymupdf", "ultralytics"):
        try:
            __import__(mod)
            ok &= check(True, f"{mod} 可导入")
        except Exception as e:
            ok &= check(False, f"{mod} 可导入", str(e))
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        ok &= check(True, "PyTorch", torch.cuda.get_device_name(0) if has_cuda else "CPU 模式")
    except Exception as e:
        ok &= check(False, "PyTorch", str(e))
    ok &= check(
        DEFAULT_STAGE1_PT.is_file(),
        "Stage-1 全页检测权重",
        f"{DEFAULT_STAGE1_PT.name} ({DEFAULT_STAGE1_PT.stat().st_size / 1e6:.1f} MB)" if DEFAULT_STAGE1_PT.is_file() else str(DEFAULT_STAGE1_PT),
    )
    ok &= check(
        DEFAULT_STAGE2_PT.is_file(),
        "Stage-2 1024px 条带权重",
        f"{DEFAULT_STAGE2_PT.name} ({DEFAULT_STAGE2_PT.stat().st_size / 1e6:.1f} MB)" if DEFAULT_STAGE2_PT.is_file() else str(DEFAULT_STAGE2_PT),
    )
    print("\n" + ("自检通过 [PASS]" if ok else "存在失败项,按提示修复 [FAIL]"))
    return 0 if ok else 1


def recognize_one(
    image: Path,
    out_dir: Path,
    backend: str = "visuallisten",
    full_weights: str | None = None,
    tile_weights: str | None = None,
    dpi: int = 300,
) -> dict:
    """单文件全流程: 图像/PDF(自动矢量双通道) → MusicXML → 表情 MIDI → 清单 + 预览。"""
    del backend
    t0 = time.time()
    fw = Path(full_weights or DEFAULT_STAGE1_PT)
    tw = Path(tile_weights or DEFAULT_STAGE2_PT)
    mxl_out = out_dir / "mxl" / f"{image.stem}.musicxml"
    vector_info = None
    try:
        if image.suffix.lower() == ".pdf":
            from omr.two_stage import recognize_pdf_to_musicxml
            diag = recognize_pdf_to_musicxml(image, mxl_out, fw, tw, dpi=dpi)
            vector_info = {
                "n_pages": diag.get("n_pages"),
                "vector_pages": diag.get("vector_pages"),
                "per_page_vector": diag.get("per_page_vector"),
            }
        else:
            from omr.two_stage import recognize_two_stage_to_musicxml
            diag = recognize_two_stage_to_musicxml(image, mxl_out, fw, tw)
        mxl = mxl_out if mxl_out.is_file() else None
    except Exception as e:
        return {"input": image.name, "error": f"VisualListen 识别失败: {e}"}

    if mxl is None:
        return {"input": image.name, "error": "VisualListen 未产出 MusicXML"}

    midi = out_dir / "midi" / f"{image.stem}.mid"
    midi.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(PYTHON), str(ROOT / "scripts" / "expressive_midi.py"), "--input", str(mxl), "--out", str(midi)],
        capture_output=True, timeout=600,
    )
    stats = {}
    if midi.is_file():
        from music21 import converter
        f = converter.parse(midi).flatten()
        vels = [n.volume.velocity for n in f.notes if not n.isRest]
        stats = {
            "notes": len(vels),
            "velocity_min": min(vels) if vels else None,
            "velocity_max": max(vels) if vels else None,
            "velocity_levels": len(set(vels)),
            "secs": round(time.time() - t0, 1),
        }

    manifest, preview = {}, {}
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from package_score import inventory, preview as make_preview
        from parse_header import parse_header
        ocr_lines = []
        if image.suffix.lower() != ".pdf":
            try:
                from ocr_text import ocr_page
                ocr_lines = [l["text"] for l in ocr_page(image) if l["score"] >= 0.6]
            except Exception as e:
                print(f"  [warn] OCR 通道失败: {e}", file=sys.stderr)
        manifest = inventory(mxl)
        manifest["score_info"] = parse_header(mxl, extra_text=ocr_lines)
        if vector_info is not None:
            manifest["vector_pdf"] = vector_info
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        preview = make_preview(mxl, out_dir / "preview")
    except Exception as e:
        print(f"  [warn] 清单/预览生成失败: {e}", file=sys.stderr)

    return {
        "input": image.name,
        "musicxml": str(mxl),
        "midi": str(midi),
        "manifest": str(out_dir / "manifest.json"),
        "manifest_data": manifest,
        "preview": preview,
        "vector_pdf": vector_info,
        "stats": stats,
        "diag": diag,
    }


def cmd_recognize(args):
    src = Path(args.input)
    out_dir = Path(args.out)
    images = (
        [src] if src.is_file()
        else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    )
    if not images:
        print(f"[error] 无输入图像或 PDF: {src}", file=sys.stderr)
        return 1
    results = []
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] 识别 ({args.backend}) {img.name} ...")
        results.append(recognize_one(
            img, out_dir / img.stem, backend=args.backend,
            full_weights=args.full_weights, tile_weights=args.tile_weights,
            dpi=args.dpi,
        ))
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ok = sum(1 for r in results if "musicxml" in r)
    print(f"\n完成: {ok}/{len(images)} 份成功, 结果: {out_dir / 'results.json'}")
    return 0


def cmd_render(args):
    return subprocess.call([
        str(PYTHON), str(ROOT / "scripts" / "render_scores.py"),
        "--input", args.input, "--out", args.out,
        "--scale", str(args.scale),
    ])


def cmd_eval(args):
    return subprocess.call([
        str(PYTHON), str(ROOT / "scripts" / "evaluate.py"),
        "--images", args.images, "--sources", args.sources,
        "--out", args.out, "--filter", args.filter, "--limit", str(args.limit),
    ])


def cmd_pipeline(args):
    return subprocess.call([
        str(PYTHON), str(ROOT / "scripts" / "pipeline.py"),
        "--sources", args.sources, "--out", args.out, "--scale", str(args.scale),
        "--limit", str(args.limit), "--filter", args.filter,
        "--templates", args.templates,
    ] + (["--cv-boost"] if args.cv_boost else []))


def cmd_serve(args):
    import uvicorn
    sys.path.insert(0, str(ROOT / "scripts"))
    from serve_web import app
    print(f"Web 工作台: http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="VisualListen OMR CLI: 乐谱图片/PDF → MusicXML + 表情 MIDI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="环境自检")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("recognize", help="谱面图像/PDF/目录 → MusicXML + manifest.json + 表情 MIDI")
    p.add_argument("input")
    p.add_argument("--out", default="data/results")
    p.add_argument("--backend", default="visuallisten", choices=["visuallisten"])
    p.add_argument("--full-weights", default=None)
    p.add_argument("--tile-weights", default=None)
    p.add_argument("--dpi", type=int, default=300)
    p.set_defaults(fn=cmd_recognize)

    p = sub.add_parser("render", help="渲染符号源为纯净高清谱面图像")
    p.add_argument("input")
    p.add_argument("--out", default="data/rendered")
    p.add_argument("--scale", type=int, default=60)
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("eval", help="冻结评测集指标(音符F1/力度F1/velocity相似度)")
    p.add_argument("--images", default="data/eval_set/clean60")
    p.add_argument("--sources", default="data/eval_sources")
    p.add_argument("--out", default="data/eval_results.json")
    p.add_argument("--filter", default="")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("pipeline", help="MVP 实验闭环")
    p.add_argument("--sources", default="data/eval_sources")
    p.add_argument("--out", default="data/pipeline_run")
    p.add_argument("--scale", type=int, default=120)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--filter", default="")
    p.add_argument("--cv-boost", action="store_true")
    p.add_argument("--templates", default="data/templates")
    p.set_defaults(fn=cmd_pipeline)

    p = sub.add_parser("serve", help="Web 精校工作台")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
