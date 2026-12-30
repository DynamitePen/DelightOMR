"""兼容入口:实现已移至 omr.expression。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.expression import render_expressive  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--default-bpm", type=float, default=120)
    args = ap.parse_args()
    stats = render_expressive(Path(args.input), Path(args.out), args.default_bpm)
    print(f"[OK] 输出: {stats['out']}")
    print(f"    音符 {stats['notes']} | 力度记号 {stats['dynamics']} | "
          f"渐强渐弱 {stats['hairpins']} | 发音法修饰 {stats['articulation_notes']} | "
          f"连音 legato {stats['legato_notes']} | tempo 事件 {stats['tempo_events']}")


if __name__ == "__main__":
    main()
