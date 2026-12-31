"""scripts/download_weights.py — 从 HuggingFace Hub 下载 7 个核心权重到本地。

用法:
    python scripts/download_weights.py

环境变量:
    OMR_WEIGHTS_REPO   HF 仓库 id(默认 YOUR_USERNAME/DelightOMR-weights,请改成实际值)
    HF_ENDPOINT        HF 镜像(国内无代理时设 https://hf-mirror.com)
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.paths import WEIGHT_FILES  # noqa: E402

HF_REPO = os.environ.get("OMR_WEIGHTS_REPO", "YOUR_USERNAME/DelightOMR-weights")


def main():
    from huggingface_hub import hf_hub_download
    n_ok = 0
    for hf_name, target in WEIGHT_FILES:
        target = Path(target)
        if target.is_file():
            print(f"[跳过] 已存在 {target.name}", flush=True)
            n_ok += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"下载 {hf_name} ...", flush=True)
        try:
            local = hf_hub_download(repo_id=HF_REPO, filename=hf_name,
                                    local_dir_use_symlinks=False)
        except Exception as e:  # noqa: BLE001
            print(f"[失败] {hf_name}: {str(e)[:120]}", file=sys.stderr)
            continue
        shutil.copy(local, str(target))
        print(f"  -> {target}", flush=True)
        n_ok += 1
    print(f"\n完成 {n_ok}/{len(WEIGHT_FILES)}。可运行 `python cli.py doctor` 自检。")


if __name__ == "__main__":
    main()
