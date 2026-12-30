"""TrOMR vs Audiveris 同协议对比(单谱表页)。

对每个页面:TrOMR 三流 → MusicXML → metrics_with_hyp;Audiveris → evaluate_page。
输出对比表与 CSV。

用法:
    python scripts/tromr_eval.py --images data/eval_set/clean120 --sources data/eval_sources
        --filter "accident" --out data/tromr_eval
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music21 import converter  # noqa: E402
from omr.evaluate import evaluate_page, metrics_with_hyp  # noqa: E402
from omr.evaluate import pair_images  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TROMR_PY = ROOT / "tools" / "tromr_venv" / "Scripts" / "python.exe"
MAIN_PY = ROOT / ".venv" / "Scripts" / "python.exe"


def run_tromr(image: Path, out_json: Path):
    env = dict(__import__("os").environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # 彻底禁用 GPU(空字符串不生效;窄条带触发 CUDA 越界)
    r = subprocess.run([str(TROMR_PY), str(ROOT / "scripts" / "_tromr_predict.py"),
                        str(image), str(out_json)],
                       env=env, check=False, capture_output=True, timeout=900)
    if not out_json.is_file():
        log = out_json.with_suffix(".err.txt")
        log.write_text(r.stderr.decode(errors="replace")[-1500:], encoding="utf-8")
    return out_json.is_file()


def tromr_crops_to_mxl(png: Path, tmp: Path, out_mxl: Path) -> int:
    """整页 → 系统条带 → 逐带 TrOMR → 事件合并(带间偏移)→ MusicXML。返回条带数。"""
    from omr.crop import crop_systems
    from omr.io import imread_gray
    import tromr_to_mxl as t2m

    img = imread_gray(png)
    crops = crop_systems(img)
    if not crops:
        return 0
    all_events, clefs, keys = [], [], []
    offset = 0.0
    for k, (crop, y0, y1) in enumerate(crops):
        cpath = tmp / f"{png.stem}_s{k}.png"
        cv2_write(crop, cpath)
        streams = tmp / f"{png.stem}_s{k}.json"
        if not run_tromr(cpath, streams):
            continue
        data = json.loads(streams.read_text(encoding="utf-8"))
        events, c_, k_ = t2m.streams_to_events(data["rhythm"], data["pitch"], data["lift"])
        if k == 0:
            clefs, keys = c_, k_
        end = max([e.get("onset", 0) + e.get("dur", 0) for e in events
                   if not e.get("barline")], default=0)
        for e in events:
            if not e.get("barline"):
                e["onset"] += offset
        all_events.extend(events)
        offset += max(end, 0.5)
    if not all_events:
        return len(crops)
    sc = t2m.events_to_score(all_events, clefs, keys)
    sc.write("musicxml", out_mxl)
    return len(crops)


def cv2_write(crop, path):
    import cv2
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(path), crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/eval_set/clean120")
    ap.add_argument("--sources", default="data/eval_sources")
    ap.add_argument("--filter", default="")
    ap.add_argument("--out", default="data/tromr_eval")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pairs = pair_images(Path(args.images), Path(args.sources))
    if args.filter:
        pairs = [(s, p) for s, p in pairs if args.filter in p.name]
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"对比页数: {len(pairs)}")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="tromr_eval_"))  # ASCII 临时区(TrOMR/cv2 中文路径坑)
    rows = []

    for si, (src, png) in enumerate(pairs, 1):
        print(f"\n[{si}/{len(pairs)}] {png.name}")
        ascii_img = tmp / png.name
        shutil.copy2(png, ascii_img)
        streams = tmp / f"{png.stem}.json"
        tromr_mxl = tmp / f"{png.stem}.mxl"

        row = {"page": png.name}
        # ---- TrOMR(整页,不公平基线)----
        try:
            if run_tromr(ascii_img, streams):
                subprocess.run([str(MAIN_PY), str(ROOT / "scripts" / "tromr_to_mxl.py"),
                                "--streams", str(streams), "--out", str(tromr_mxl)],
                               check=False, capture_output=True, timeout=600)
                if tromr_mxl.is_file():
                    hyp = converter.parse(tromr_mxl).flatten()
                    m = metrics_with_hyp(src, png, hyp)
                    row.update({"tromr_note_f1": m["note_f1"],
                                "tromr_notes_hyp": m["notes_hyp"],
                                "tromr_dyn_hyp": m["dyn_hyp"]})
                else:
                    row["tromr_error"] = "转 mxl 失败"
            else:
                row["tromr_error"] = "TrOMR 推理失败"
        except Exception as e:
            row["tromr_error"] = str(e)
        # ---- TrOMR(系统裁剪,公平输入)----
        try:
            crop_mxl = tmp / f"{png.stem}_crops.mxl"
            n_sys = tromr_crops_to_mxl(png, tmp, crop_mxl)
            if crop_mxl.is_file():
                hyp = converter.parse(crop_mxl).flatten()
                m = metrics_with_hyp(src, png, hyp)
                row.update({"tromr_crop_note_f1": m["note_f1"],
                            "tromr_crop_notes_hyp": m["notes_hyp"],
                            "n_systems": n_sys})
            else:
                row["tromr_crop_error"] = f"裁剪合并失败({n_sys} 带)"
        except Exception as e:
            row["tromr_crop_error"] = str(e)
        # ---- Audiveris ----
        try:
            m = evaluate_page(src, png, out_root / "audiveris_cache")
            row.update({"audiveris_note_f1": m.get("note_f1"),
                        "audiveris_notes_hyp": m.get("notes_hyp"),
                        "audiveris_dyn_f1": m.get("dyn_f1"),
                        "notes_truth": m.get("notes_truth")})
        except Exception as e:
            row["audiveris_error"] = str(e)
        rows.append(row)
        print(f"  TrOMR: note_f1={row.get('tromr_note_f1')} | "
              f"Audiveris: note_f1={row.get('audiveris_note_f1')}")

    def mean(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {"n_pages": len(rows),
               "tromr_note_f1_mean": mean("tromr_note_f1"),
               "tromr_crop_note_f1_mean": mean("tromr_crop_note_f1"),
               "audiveris_note_f1_mean": mean("audiveris_note_f1")}
    (out_root / "summary.json").write_text(
        json.dumps({"summary": summary, "per_page": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with (out_root / "report.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["page", "notes_truth", "tromr_note_f1", "tromr_notes_hyp",
                  "audiveris_note_f1", "audiveris_notes_hyp", "audiveris_dyn_f1",
                  "tromr_error", "audiveris_error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
