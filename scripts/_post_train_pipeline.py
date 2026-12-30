"""训练完成后自动链式流水线:等训练结束 → 逐类验证 → yolo_boost 全量评测 → 追加报告。

后台运行(.venv python),不依赖嵌套 pwsh。
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
RUN = ROOT / "runs" / "detect" / "data" / "runs" / "doremi_yolo11s_640"
CSV = RUN / "results.csv"


def lines_of():
    if not CSV.is_file():
        return 0
    return len(CSV.read_text(encoding="utf-8").splitlines()) - 1


def main():
    print("[链式] 等待训练结束…", flush=True)
    last, stable = -1, 0
    deadline = time.time() + 150 * 60
    while time.time() < deadline:
        time.sleep(60)
        n = lines_of()
        if n == last:
            stable += 1
        else:
            stable, last = 0, n
        if stable >= 6 and n > 1:
            print(f"[链式] 训练结果 6 分钟无增长(epoch={n}),视为完成", flush=True)
            break
    else:
        print("[链式] 等待超时", flush=True)

    # 1) 逐类验证
    print("=== 逐类验证 ===", flush=True)
    r1 = subprocess.run(
        [str(PY), str(ROOT / "scripts" / "val_doremi_classes.py"),
         "--weights", str(RUN / "weights" / "best.pt")],
        capture_output=True, text=True, timeout=1800)
    (ROOT / "data" / "runs" / "val_doremi_classes.txt").write_text(
        r1.stdout + r1.stderr, encoding="utf-8")
    print(r1.stdout[-1500:], flush=True)

    # 2) 训练检测器补检全量评测
    print("=== yolo_boost 全量评测 ===", flush=True)
    r2 = subprocess.run(
        [str(PY), str(ROOT / "scripts" / "yolo_boost_eval.py"),
         "--pool", str(ROOT / "data" / "pipeline_pool6"),
         "--sources", str(ROOT / "data" / "eval_pool"),
         "--weights", str(RUN / "weights" / "best.pt"),
         "--out", str(ROOT / "data" / "yolo_boost_eval")],
        capture_output=True, text=True, timeout=7200)
    (ROOT / "data" / "runs" / "yolo_boost_eval_out.txt").write_text(
        r2.stdout + r2.stderr, encoding="utf-8")
    print(r2.stdout[-1500:], flush=True)

    # 3) 追加夜间报告
    report = ROOT / "docs" / "07-夜间迭代报告.md"
    summary = (ROOT / "data" / "yolo_boost_eval" / "summary.json")
    block = "\n## 训练完成自动追加(自动流水线)\n\n"
    if summary.is_file():
        block += f"- 补检评测汇总(data/yolo_boost_eval/summary.json):\n```json\n{summary.read_text(encoding='utf-8')}\n```\n"
    block += f"- 逐类验证: data/runs/val_doremi_classes.txt\n"
    with report.open("a", encoding="utf-8") as f:
        f.write(block)
    print("[链式] 全部完成", flush=True)


if __name__ == "__main__":
    main()
