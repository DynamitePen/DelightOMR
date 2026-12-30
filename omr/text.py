"""omr.text — 文字层:页首 OCR(RapidOCR)+ 乐曲信息头解析(BPM/调号/拍号/标题)。"""
import json
import re
from pathlib import Path

from music21 import converter

from omr.io import imread_gray
from omr.italian import interpret_italian
from omr import italian as _ITALIAN

TEMPO_WORDS = _ITALIAN.TEMPO_WORDS  # 兼容导出(omr.italian 为权威词表)
BPM_RE = re.compile(r"(?:♩|q|=|＝)\s*=?\s*(\d{2,3})")
KEY_CN_RE = re.compile(r"\b1\s*=\s*([A-G](?:#|b)?)\b", re.I)


def ocr_page(image_path: Path, engine=None):
    """页首 1/4 优先的文字 OCR;返回 [{text, score}]。"""
    img = imread_gray(image_path)
    if img is None:
        return []
    if engine is None:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()
    top = img[: img.shape[0] // 4]
    lines, seen = [], set()
    for region in (top, img):
        result, _ = engine(region)
        if not result:
            continue
        for _box, text, score in result:
            key = (text, round(float(score), 2))
            if key not in seen:
                seen.add(key)
                lines.append({"text": text, "score": round(float(score), 3)})
    return lines


def parse_header(mxl_path: Path, extra_text: list | None = None) -> dict:
    """乐曲信息头:BPM/速度词、调号、拍号、标题/作者的结构化提取。"""
    score = converter.parse(mxl_path)
    flat = score.flatten()
    info = {
        "title": score.metadata.title or "",
        "composer": score.metadata.composer or "",
        "work_title": score.metadata.alternativeTitle or "",
    }
    bpm_candidates = []
    for mm in flat.getElementsByClass("MetronomeMark"):
        if mm.number:
            bpm_candidates.append(("metronome", float(mm.number)))
        elif mm.text:
            interp = interpret_italian(mm.text)
            if interp and interp["bpm"]:
                bpm_candidates.append(("word", interp["bpm"]))
    ocr_lines = list(extra_text or [])
    texts = [t.content or "" for t in flat.getElementsByClass("TextExpression")] + ocr_lines
    all_text = " | ".join(texts)
    for m in BPM_RE.finditer(all_text):
        v = int(m.group(1))
        if 30 <= v <= 300:
            bpm_candidates.append(("text", v))
    for t in texts:
        interp = interpret_italian(t)
        if interp and interp["bpm"]:
            bpm_candidates.append(("word", interp["bpm"]))
    info["tempo"] = {
        "candidates": bpm_candidates,
        "bpm": bpm_candidates[0][1] if bpm_candidates else None,
        "source": bpm_candidates[0][0] if bpm_candidates else None,
    }
    head = " ".join(texts[:4])
    m = KEY_CN_RE.search(head)
    if m and not flat.getElementsByClass("KeySignature"):
        info["key_hint_1eq"] = m.group(1)
    ks = flat.getElementsByClass("KeySignature")
    ts = flat.getElementsByClass("TimeSignature")
    info["key_signature"] = ks[0].name if ks else "C major(无升降记号)"
    info["time_signature"] = ts[0].ratioString if ts else None
    if not info["title"] and ocr_lines:
        info["title"] = ocr_lines[0]
    if not info["composer"] and len(ocr_lines) > 1:
        info["composer"] = ocr_lines[1]
    info["ocr_text_lines"] = ocr_lines
    info["raw_text_lines"] = texts[:12]
    return info


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mxl", required=True)
    args = ap.parse_args()
    print(json.dumps(parse_header(Path(args.mxl)), ensure_ascii=False, indent=2))
