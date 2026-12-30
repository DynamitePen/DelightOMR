"""TrOMR 预测驱动(tools/tromr_venv 专用):图片 → 三流 JSON。

用法:
    tools\\tromr_venv\\Scripts\\python.exe scripts\\_tromr_predict.py <image> <out.json>
"""
import json
import os
import sys
from pathlib import Path

TROMR_ROOT = Path(__file__).resolve().parent.parent / "tools" / "models" / "Polyphonic-TrOMR-master"
sys.path.insert(0, str(TROMR_ROOT))
sys.path.insert(0, str(TROMR_ROOT / "tromr"))
os.chdir(str(TROMR_ROOT / "tromr"))

from configs import getconfig  # noqa: E402
from staff2score import StaffToScore  # noqa: E402


def main():
    image = sys.argv[1]
    out_json = sys.argv[2]
    args = getconfig(os.path.join(os.getcwd(), "workspace", "config.yaml"))
    handler = StaffToScore(args)
    rhythm, pitch, lift = handler.predict(image)
    data = {"rhythm": rhythm[0], "pitch": pitch[0], "lift": lift[0]}
    Path(out_json).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"OK {len(data['rhythm'])}")


if __name__ == "__main__":
    main()
