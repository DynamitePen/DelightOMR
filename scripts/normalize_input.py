"""模块 1 · 输入统一化:把 PDF/照片/扫描件统一成"标准谱面页"(灰度、纠偏、300 DPI)。

- PDF:用 pypdfium2 逐页渲染成灰度 PNG(约 300 DPI)
- 图像:自动纠偏——谱线是最可靠的参考,用谱线行投影检测主方向并旋转回正
- 输出:data/normalized/<stem>-pN.png,后续识别/评测都用这套标准输入

用法:
    python scripts/normalize_input.py --input xx.pdf --out data/normalized
    python scripts/normalize_input.py --input xx.png --out data/normalized
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.io import imread_gray  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def deskew(img_gray, max_angle=8.0):
    """用水平形态学开运算提取长谱线 + HoughLinesP 检测真实倾斜角并旋回正。返回 (图像, 角度°)。"""
    import math
    h, w = img_gray.shape
    inv = (255 - img_gray) if img_gray.mean() > 127 else img_gray
    bw = (inv > 100).astype(np.uint8) * 255
    klen = max(35, w // 45)
    horiz = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)),
    )
    lines = cv2.HoughLinesP(
        horiz, 1, np.pi / 720.0,
        threshold=max(80, w // 15),
        minLineLength=max(120, w // 8),
        maxLineGap=15,
    )
    if lines is None:
        return img_gray, 0.0
    angles = []
    for seg in lines:
        x1, y1, x2, y2 = (int(v) for v in np.asarray(seg).reshape(4))
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2 - x1 < 40:
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(ang) <= max_angle:
            angles.append(ang)
    if len(angles) < 8:
        return img_gray, 0.0
    arr = np.array(angles, dtype=np.float64)
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    if iqr > 0.8:
        return img_gray, 0.0
    angle = float(np.median(arr))
    if abs(angle) < 0.25 or abs(angle) > max_angle:
        return img_gray, 0.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img_gray, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderValue=255,
    ), angle


def pdf_pages(pdf_path: Path, out_dir: Path, dpi: int = 300):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    n = len(pdf)
    out = []
    for i in range(n):
        page = pdf[i]
        scale = dpi / 72.0
        bmp = page.render(scale=scale)
        img = bmp.to_pil().convert("L")
        p = out_dir / f"{pdf_path.stem}-p{i + 1}.png"
        img.save(p)
        out.append(p)
    pdf.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/normalized")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-deskew", action="store_true")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = []
    if src.suffix.lower() == ".pdf":
        print(f"PDF 逐页渲染({args.dpi} DPI)...")
        pages = pdf_pages(src, out_dir, args.dpi)
    elif src.is_dir():
        pages = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    elif src.is_file():
        pages = [src]
    else:
        print(f"[error] 路径不存在: {src}", file=sys.stderr)
        sys.exit(1)

    for p in pages:
        img = imread_gray(p)
        if img is None:
            continue
        angle = 0.0
        if not args.no_deskew and p.suffix.lower() in IMG_EXTS:
            img, angle = deskew(img)
        if angle:
            ok, buf = cv2.imencode(".png", img)
            if ok:
                p.write_bytes(buf.tobytes())
        print(f"  {p.name}: {img.shape[1]}x{img.shape[0]}{'  纠偏 %.2f°' % angle if angle else ''}")

    print(f"完成: {len(pages)} 页 → {out_dir}")


if __name__ == "__main__":
    main()
