"""从语料中筛选带表情记号的钢琴谱,构建扩充评测池。

力度/kern 写法:数据行 token(如 4.ff、8p)、解释行(*f、*<()、渐强渐弱 <( 与 >)。
用法:
    python scripts/build_eval_pool.py --corpus data/corpus/kernscores --out data/eval_pool --per-repo 3 --max 24
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

DYN_RE = re.compile(r"\b(f|ff|fff|ffff|p|pp|ppp|pppp|mp|mf|sfz|sf|fp|rfz)\b|<\(|>\)|\.(f|p|mf|sfz)\b")


def has_expression(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith("!") or not line.strip():
            continue
        if DYN_RE.search(line):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/kernscores")
    ap.add_argument("--out", default="data/eval_pool")
    ap.add_argument("--per-repo", type=int, default=3)
    ap.add_argument("--max", type=int, default=24)
    args = ap.parse_args()

    root = Path(args.corpus)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    picked = []
    for repo in sorted(p for p in root.iterdir() if p.is_dir()):
        hits = []
        for krn in sorted((repo / "kern").glob("*.krn")):
            if has_expression(krn):
                hits.append(krn)
            if len(hits) >= args.per_repo:
                break
        picked.extend(hits)
        if hits:
            print(f"  {repo.name}: {len(hits)} 首入选")
        if len(picked) >= args.max:
            break

    for src in picked:
        shutil.copy2(src, out / src.name)
    print(f"\n评测池: {len(picked)} 个带表情乐谱 → {out}")


if __name__ == "__main__":
    main()
