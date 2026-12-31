"""build_v25_grand_index.py — 构建零泄漏 DelightOMR v2.5 大谱表左右手联合索引。

从 D:/omr_data/delightomr_v2/{train,val}_measures.jsonl 直接配对:
- 2 谱表钢琴曲: (staff 1, staff 2)
- 3 谱表艺术歌曲/伴奏谱: (staff 2, staff 3)
严守 dataset_v3 train / forever_test 曲目级零重叠隔离。
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.v25_grand import build_grand_vocab, encode_grand_tokens  # noqa: E402

SRC_ROOT = Path(rstr(DATA_ROOT / "delightomr_v2"))
OUT_ROOT = Path(rstr(DATA_ROOT / "delightomr_v25_grand"))
MAX_W = 640
MAX_TOKS = 224


def _build_split(split: str) -> tuple[list[dict], Counter]:
    by_pm: dict[tuple[str, int, int], dict[int, dict]] = defaultdict(dict)
    src_p = SRC_ROOT / f"{split}_measures.jsonl"
    for ln in src_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        by_pm[(r["piece_id"], int(r["page"]), int(r["measure"]))][int(r["staff"])] = r

    out: list[dict] = []
    skipped = Counter()
    for (pid, pg, mn), d in sorted(by_pm.items()):
        if len(d) == 2 and 1 in d and 2 in d:
            r_rh, r_lh = d[1], d[2]
            pair_kind = "2st_12"
        elif len(d) == 3 and 2 in d and 3 in d:
            r_rh, r_lh = d[2], d[3]
            pair_kind = "3st_23"
        else:
            skipped["other_staff_layout"] += 1
            continue

        if r_rh["ts"] != r_lh["ts"]:
            skipped["ts_mismatch"] += 1
            continue
        if r_rh["key"] != r_lh["key"]:
            skipped["key_mismatch"] += 1
            continue
        w_shared = max(int(r_rh["w"]), int(r_lh["w"]))
        if w_shared > MAX_W:
            skipped["too_wide"] += 1
            continue
        toks = encode_grand_tokens(r_rh["tokens"], r_lh["tokens"])
        if len(toks) > MAX_TOKS:
            skipped["too_long"] += 1
            continue
        p_rh, p_lh = Path(r_rh["img"]), Path(r_lh["img"])
        if not (p_rh.is_file() and p_lh.is_file()):
            skipped["missing_file"] += 1
            continue
        out.append({
            "piece_id": pid,
            "split": split,
            "page": pg,
            "measure": mn,
            "kind": pair_kind,
            "img_rh": str(p_rh),
            "img_lh": str(p_lh),
            "w": w_shared,
            "clef_rh": r_rh["clef"],
            "clef_lh": r_lh["clef"],
            "key": int(r_rh["key"]),
            "ts": r_rh["ts"],
            "tokens": toks,
        })
    return out, skipped


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    vocab = build_grand_vocab(SRC_ROOT / "vocab.json")
    vocab.save(OUT_ROOT / "vocab.json")

    tr_recs, tr_skip = _build_split("train")
    va_recs, va_skip = _build_split("val")

    tr_pids = {r["piece_id"] for r in tr_recs}
    va_pids = {r["piece_id"] for r in va_recs}
    overlap = tr_pids & va_pids
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"

    (OUT_ROOT / "train_grand.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_recs) + "\n",
        encoding="utf-8",
    )
    (OUT_ROOT / "val_grand.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in va_recs) + "\n",
        encoding="utf-8",
    )
    stats = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vocab_size": len(vocab),
        "train_pairs": len(tr_recs),
        "val_pairs": len(va_recs),
        "train_pieces": len(tr_pids),
        "val_pieces": len(va_pids),
        "piece_overlap": len(overlap),
        "train_by_prefix": dict(Counter(r["piece_id"].split("_")[0] for r in tr_recs)),
        "val_by_prefix": dict(Counter(r["piece_id"].split("_")[0] for r in va_recs)),
        "train_by_kind": dict(Counter(r["kind"] for r in tr_recs)),
        "val_by_kind": dict(Counter(r["kind"] for r in va_recs)),
        "train_skipped": dict(tr_skip),
        "val_skipped": dict(va_skip),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_ROOT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
