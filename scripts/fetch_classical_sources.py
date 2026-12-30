"""下载古典乐谱符号源(渲染配对数据的真值来源)。

用法:
    python scripts/fetch_classical_sources.py --source classical-kern --out data/sources
    python scripts/fetch_classical_sources.py --source openscore-lieder --out data/sources

说明:
  - classical-kern:KernScores 官方分发仓库(贝多芬/莫扎特/海顿钢琴奏鸣曲 + 巴赫众赞歌),
    kern 编码含力度/发音法/速度记录,Verovio 可直接渲染。
  - openscore-lieder:OpenScore Lieder 语料(MuseScore 源文件,CC0)。
  - Mutopia 仓库体积大且主要为 LilyPond 源,暂按需手工下载单曲。
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

SOURCES = {
    "classical-kern": {
        # KernScores 官方分发仓库(humdrum-data 的 LIST 文件指向这些)
        "repos": [
            ("craigsapp", "beethoven-piano-sonatas"),
            ("craigsapp", "mozart-piano-sonatas"),
            ("craigsapp", "haydn-piano-sonatas"),
            ("craigsapp", "bach-370-chorales"),
        ],
        "keep_dirs": ("kern",),
        "note": "kern 格式古典乐谱,含 dynamics/articulation/*MM 速度记录",
    },
    "openscore-lieder": {
        "url": "https://codeload.github.com/OpenScore/Lieder/zip/refs/heads/master",
        "keep_prefixes": None,  # 全部保留
        "note": "MuseScore 源文件(CC0),可导出 MusicXML 后渲染",
    },
}


def download_zip(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "omr-project"})
    return urlopen(req, timeout=600).read()


def extract_zip(data: bytes, dest: Path, keep_prefixes=None, keep_dirs=()):
    """解压 GitHub zip;keep_prefixes 按全路径前缀,keep_dirs 按目录名(如 kern/)。"""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = []
        for n in z.namelist():
            parts = n.split("/")
            if not parts or parts[-1] == "":
                continue
            keep = (keep_prefixes is None
                    or any(n.startswith(p) for p in keep_prefixes))
            if not keep and keep_dirs and any(d in parts[:-1] for d in keep_dirs):
                keep = True
            if keep:
                members.append(n)
        for name in members:
            info = z.getinfo(name)
            rel = Path(*Path(name).parts[1:])  # 去掉仓库顶层目录名
            target = dest / rel
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        return len(members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=list(SOURCES))
    ap.add_argument("--out", default="data/sources")
    args = ap.parse_args()

    cfg = SOURCES[args.source]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / args.source

    if "repos" in cfg:  # 多仓库模式(classical-kern)
        total = 0
        for owner, repo in cfg["repos"]:
            url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/master"
            print(f"[{args.source}] 下载 {owner}/{repo} ...")
            try:
                data = download_zip(url)
            except Exception as e:
                print(f"  [error] {owner}/{repo}: {e}", file=sys.stderr)
                continue
            n = extract_zip(data, dest / repo, keep_dirs=cfg.get("keep_dirs", ()))
            total += n
            print(f"  {repo}: {len(data) / 1e6:.2f} MB 压缩包,解压 {n} 个文件")
        print(f"完成: 共解压 {total} 个文件到 {dest}")
        print(f"  ({cfg['note']})")
        return

    print(f"[{args.source}] 下载 {cfg['url']} ...")
    try:
        data = download_zip(cfg["url"])
    except Exception as e:
        print(f"[error] 下载失败: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"  下载完成: {len(data) / 1e6:.1f} MB")
    n = extract_zip(data, dest, keep_prefixes=cfg["keep_prefixes"])
    print(f"  解压 {n} 个文件到 {dest}")
    print(f"  ({cfg['note']})")


if __name__ == "__main__":
    main()
