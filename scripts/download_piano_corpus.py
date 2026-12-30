"""批量下载带表情的钢琴五线谱符号源(10GB 语料计划的第一步)。

来源:
  - KernScores 键盘乐谱仓库(清单 data/corpus/kern_piano_repos.txt,含力度/发音法/速度记录)
  - OpenScore Lieder(钢琴伴奏艺术歌曲,CC0 MuseScore 源)
  - Mutopia 全库打包(可选,URL 可配置)

用法:
    python scripts/download_piano_corpus.py --out data/corpus
    python scripts/download_piano_corpus.py --out data/corpus --skip-kern
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

OPENSCORE_LIEDER = ("openscore-lieder",
                    "https://codeload.github.com/OpenScore/Lieder/zip/refs/heads/master")


def download(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "omr-project"})
    return urlopen(req, timeout=600).read()


def fetch_repo(owner: str, repo: str, dest: Path):
    """下载 GitHub 仓库 zip(master→main 回退),解压 kern/*.krn。"""
    target = dest / repo
    if (target / "kern").is_dir() and list((target / "kern").glob("*.krn")):
        print(f"  [skip] {owner}/{repo} 已存在")
        return 0, 0
    for branch in ("master", "main"):
        url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{branch}"
        try:
            data = download(url)
        except Exception as e:
            print(f"  [warn] {owner}/{repo}@{branch}: {e}", file=sys.stderr)
            continue
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            krns = [n for n in z.namelist() if "/kern/" in n and n.endswith(".krn")]
            for n in krns:
                parts = n.split("/")
                rel = Path(*parts[1:])
                t = target / rel
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(z.read(n))
            print(f"  [OK] {owner}/{repo}: {len(data) / 1e6:.1f} MB 压缩包,"
                  f" {len(krns)} 个 kern 文件")
            return len(krns), len(data)
    print(f"  [fail] {owner}/{repo} 全部分支下载失败", file=sys.stderr)
    return 0, 0


def fetch_openscore(dest: Path):
    target = dest / "OpenScore-Lieder"
    if target.is_dir() and any(target.rglob("*")):
        print("  [skip] OpenScore Lieder 已存在")
        return 0, 0
    for branch in ("master", "main"):
        url = f"https://codeload.github.com/OpenScore/Lieder/zip/refs/heads/{branch}"
        try:
            data = download(url)
            break
        except Exception as e:
            print(f"  [warn] OpenScore@{branch}: {e}", file=sys.stderr)
    else:
        print("  [fail] OpenScore Lieder 下载失败", file=sys.stderr)
        return 0, 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        n = 0
        for info in z.infolist():
            parts = info.filename.split("/")
            if not parts or parts[-1] == "":
                continue
            rel = Path(*parts[1:])
            t = target / rel
            if info.is_dir():
                t.mkdir(parents=True, exist_ok=True)
            else:
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(z.read(info))
                n += 1
        print(f"  [OK] OpenScore Lieder: {len(data) / 1e6:.1f} MB, {n} 个文件")
        return n, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--repo-list", default="data/corpus/kern_piano_repos.txt")
    ap.add_argument("--skip-kern", action="store_true")
    ap.add_argument("--skip-openscore", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    total_files = total_bytes = 0

    if not args.skip_kern:
        lst = Path(args.repo_list)
        if not lst.is_file():
            print(f"[error] 仓库清单不存在: {lst}", file=sys.stderr)
            sys.exit(1)
        repos = [l.strip() for l in lst.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]
        print(f"=== KernScores 键盘乐谱({len(repos)} 个仓库)===")
        for entry in repos:
            owner, repo = entry.split("/", 1)
            n, b = fetch_repo(owner, repo, out / "kernscores")
            total_files += n
            total_bytes += b

    if not args.skip_openscore:
        print("=== OpenScore Lieder ===")
        n, b = fetch_openscore(out)
        total_files += n
        total_bytes += b

    print(f"\n本轮合计: {total_files} 个符号源文件,"
          f" 压缩包流量 {total_bytes / 1e6:.1f} MB")
    total_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"当前语料目录大小: {total_mb / 1024:.2f} GB")


if __name__ == "__main__":
    main()
