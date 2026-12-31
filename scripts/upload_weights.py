"""scripts/upload_weights.py — 把 7 个本地权重上传到 HuggingFace Hub。

前置:
    1. pip install huggingface_hub(已在 requirements.txt)
    2. huggingface-cli login(或用 HF_TOKEN 环境变量)
    3. 设置 OMR_WEIGHTS_REPO 为你的仓库 id(默认 YOUR_USERNAME/DelightOMR-weights)

用法:
    python scripts/upload_weights.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.paths import WEIGHT_FILES  # noqa: E402

HF_REPO = os.environ.get("OMR_WEIGHTS_REPO", "YOUR_USERNAME/DelightOMR-weights")


def main():
    from huggingface_hub import HfApi, upload_file
    api = HfApi()
    try:
        api.create_repo(repo_id=HF_REPO, repo_type="model", exist_ok=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 建仓失败(可能已存在): {str(e)[:100]}", file=sys.stderr)

    n_ok = 0
    for hf_name, local_path in WEIGHT_FILES:
        local_path = Path(local_path)
        if not local_path.is_file():
            print(f"[跳过] 本地缺失 {local_path}", file=sys.stderr)
            continue
        print(f"上传 {hf_name} ({local_path.stat().st_size/1e6:.1f} MB) ...", flush=True)
        upload_file(path_or_fileobj=str(local_path), path_in_repo=hf_name,
                    repo_id=HF_REPO, repo_type="model")
        n_ok += 1
    print(f"\n完成 {n_ok}/{len(WEIGHT_FILES)}。别人即可: python scripts/download_weights.py")


if __name__ == "__main__":
    main()
