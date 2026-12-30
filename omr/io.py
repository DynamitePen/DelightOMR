"""omr.io — 输入输出公共工具（中文路径安全、纯内存 Verovio 加载、resvg_py 栅格化）。"""
from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import verovio

_CACHE: Path | None = None


def imread_gray(path):
    """cv2.imread 不支持含中文路径 → np.fromfile + imdecode（零临时文件，便携）。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def png_size(p: Path):
    """从 PNG IHDR 读宽高。"""
    with open(p, "rb") as f:
        d = f.read(24)
    if d[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"非 PNG 文件: {p}")
    return int.from_bytes(d[16:20], "big"), int.from_bytes(d[20:24], "big")


def ensure_ascii(p: Path) -> Path:
    """兼容旧调用（如锁定的 omr/evaluate.py）：Verovio 文件 API 不支持中文时复制临时 ASCII 路径。

    新代码请优先使用 `load_verovio_data(tk, src_or_text)` 纯内存加载，零磁盘拷贝。
    """
    try:
        str(p.resolve()).encode("ascii")
        return p
    except UnicodeEncodeError:
        tmp = Path(tempfile.mkdtemp(prefix="ascii_")) / p.name
        shutil.copy2(p, tmp)
        return tmp


def ascii_resource_dir(data_dir: Path) -> Path:
    """Verovio 字体目录含中文路径时,复制一份到 ASCII 临时目录(跨进程缓存)。"""
    global _CACHE
    try:
        str(data_dir.resolve()).encode("ascii")
        return data_dir
    except UnicodeEncodeError:
        if _CACHE is None or not (_CACHE / "fonts").is_dir():
            _CACHE = Path(tempfile.gettempdir()) / "verovio_data_ascii"
            shutil.rmtree(_CACHE, ignore_errors=True)
            shutil.copytree(data_dir, _CACHE)
        return _CACHE


def make_toolkit(scale: int = 30):
    """创建配好字体资源与比例的 Verovio toolkit(所有渲染统一从这里拿)。"""
    tk = verovio.toolkit(False)
    data_dir = Path(verovio.__file__).parent / "data"
    tk.setResourcePath(str(ascii_resource_dir(data_dir)))
    if scale:
        tk.setScale(scale)
    return tk


def _extract_mxl_text(mxl_path: Path) -> str | None:
    with zipfile.ZipFile(mxl_path, "r") as zf:
        names = zf.namelist()
        target = None
        if "META-INF/container.xml" in names:
            cxml = zf.read("META-INF/container.xml").decode("utf-8", errors="ignore")
            m = re.search(r'full-path="([^"]+)"', cxml)
            if m and m.group(1) in names:
                target = m.group(1)
        if target is None:
            cands = [
                n for n in names
                if n.lower().endswith((".xml", ".musicxml"))
                and not n.upper().startswith("META-INF")
            ]
            if not cands:
                return None
            target = cands[0]
        return zf.read(target).decode("utf-8", errors="ignore")


def load_verovio_data(tk, src_or_text: str | Path) -> bool:
    """纯内存加载 MusicXML / MXL / MEI / .krn 到 Verovio（彻底绕过中文路径临时拷贝）。"""
    if isinstance(src_or_text, Path) or (
        isinstance(src_or_text, str) and "\n" not in src_or_text and Path(src_or_text).is_file()
    ):
        p = Path(src_or_text)
        if p.suffix.lower() == ".mxl":
            text = _extract_mxl_text(p)
            if not text:
                return False
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
        return bool(tk.loadData(text))
    return bool(tk.loadData(str(src_or_text)))


def svg_size(svg_path: Path):
    text = svg_path.read_text(encoding="utf-8")
    m = re.search(r'width="([\d.]+)(?:px)?"', text)
    w = int(float(m.group(1))) if m else 1600
    m = re.search(r'height="([\d.]+)(?:px)?"', text)
    h = int(float(m.group(1))) if m else 2200
    return min(w, 6000), min(h, 6000)


def svg_str_to_bgr(svg: str) -> np.ndarray:
    """用 resvg_py 将 SVG 字符串栅格化为白底 BGR 图像(纯内存，无浏览器，速度快 ~15x)。"""
    import resvg_py
    png_bytes = resvg_py.svg_to_bytes(svg)
    arr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("resvg_py 解码 PNG 失败")
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        bgr = arr[:, :, :3].astype(np.float32)
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        white = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(white, 0, 255).astype(np.uint8)
    return arr


def svg_str_to_gray(svg: str) -> np.ndarray:
    """用 resvg_py 将 SVG 字符串栅格化为白底灰度图像。"""
    return cv2.cvtColor(svg_str_to_bgr(svg), cv2.COLOR_BGR2GRAY)


def svg_to_png(svg_path: Path, png_path: Path, browser: str | None = None) -> bool:
    """用纯内存 resvg_py 栅格化 SVG → PNG（已移除无头浏览器兜底）。"""
    del browser  # 保留参数签名以兼容历史调用方
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    svg_text = Path(svg_path).read_text(encoding="utf-8")
    bgr = svg_str_to_bgr(svg_text)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return False
    png_path.write_bytes(buf.tobytes())
    return png_path.is_file() and png_path.stat().st_size > 0
