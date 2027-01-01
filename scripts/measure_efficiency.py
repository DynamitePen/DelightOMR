"""scripts/measure_efficiency.py — 效率基线表:参数量 + 文件大小(我们的模型 vs Legato 2)。

这是"更小更好"的起跑线:先量出我们站在帕累托前沿的哪个位置。
用法:
    python scripts/measure_efficiency.py
"""
import json
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUR_MODELS = [
    ("v3-NeXt2D(我们的)", r"D:\OMR-乐谱识别-项目\data\runs\delightomr_v3_next2d_best.pt", "v25"),
    ("v2.5-Grand(我们的)", r"D:\OMR-乐谱识别-项目\data\runs\delightomr_v25_grand_best.pt", "v25"),
    ("v2.5-Mega(我们的)", r"D:\OMR-乐谱识别-项目\data\runs\delightomr_v25_mega_best.pt", "v25"),
    ("v2-Pro(我们的)", r"D:\OMR-乐谱识别-项目\data\runs\delightomr_v2_pro_best.pt", "v25"),
    ("full159-YOLO(我们的)", r"D:\OMR-乐谱识别-项目\data\runs\visuallisten_full159_best.pt", "yolo"),
]
LEGATO_SFT = r"D:\omr_data\downloads\legato-2\model.safetensors"
LEGATO_SEG = r"D:\omr_data\downloads\legato-2\segmenter.pt"


def safetensors_params(path: str) -> int:
    """只读 safetensors header,统计参数量(不加载全量数据)。"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    total = 0
    for k, v in header.items():
        if k == "__metadata__":
            continue
        p = 1
        for s in v["shape"]:
            p *= s
        total += p
    return total


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def main():
    from omr.v25_infer import load_v25_bundle
    rows = []

    for name, ckpt, kind in OUR_MODELS:
        if not Path(ckpt).is_file():
            print(f"[跳过] {name}: 缺失")
            continue
        mb = Path(ckpt).stat().st_size / 1e6
        try:
            if kind == "yolo":
                from ultralytics import YOLO
                m = YOLO(ckpt)
                params = count_params(m.model)
            else:
                model, _, _ = load_v25_bundle(ckpt, device=torch.device("cpu"))
                params = count_params(model)
            rows.append((name, params, mb))
            print(f"  {name}: {params/1e6:.1f}M 参数, {mb:.1f} MB")
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: 加载失败 {str(e)[:100]}")

    # Legato 2
    lp = safetensors_params(LEGATO_SFT)
    rows.append(("Legato2-转录器", lp, Path(LEGATO_SFT).stat().st_size / 1e6))
    try:
        from ultralytics import YOLO
        seg = YOLO(LEGATO_SEG)
        sp = count_params(seg.model)
    except Exception:  # noqa: BLE001
        sp = None
    rows.append(("Legato2-分割器(YOLOv8m)", sp, Path(LEGATO_SEG).stat().st_size / 1e6))

    print("\n=== 效率基线表(更小更好 起跑线) ===")
    print(f"{'模型':24s} {'参数量':>10s} {'大小MB':>9s}")
    for n, p, mb in rows:
        pstr = f"{p/1e6:.1f}M" if p else "-"
        print(f"{n:24s} {pstr:>10s} {mb:>9.1f}")

    out = r"D:\OMR-乐谱识别-项目\data\efficiency_baseline.json"
    json.dump([{"name": n, "params": p, "size_mb": round(mb, 1)}
               for n, p, mb in rows],
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果: {out}")


if __name__ == "__main__":
    main()
