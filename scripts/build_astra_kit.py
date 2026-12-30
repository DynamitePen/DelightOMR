"""构建"通用大模型(Astra 等)vs 传统管线"三方对比实验的输入包。

产物(data/astra_kit/):
    images/<页>.png         评测页(300 DPI 渲染谱面)
    index.json              页面 → 符号源真值 的映射
    prompt_template.txt     喂给大模型的统一提示词(要求输出 MusicXML)
    README.md               操作步骤

用法:
    python scripts/build_astra_kit.py --images data/eval_set/clean120 --sources data/eval_sources
        --out data/astra_kit --n 10
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr.evaluate import pair_images, dynamics_of, flat_from_source, load_toolkit  # noqa: E402

PROMPT = """请识别这张钢琴五线谱图片,输出完整的 MusicXML(不要解释,只输出代码)。

要求:
1. 输出所有音符(音高、时值、休止符),保留多声部与和弦;
2. 保留所有力度记号(p/pp/f/ff/mf/sfz 等,写成 <dynamics>);
3. 保留渐强渐弱线(写成 <wedge type="crescendo"/"diminuendo">);
4. 保留 tempo 记号(节拍数或速度词,写成 <sound tempo> 与 <words>);
5. 保留发音法(staccato/accent/tenuto)与连音线;
6. 保留拍号、调号。
只输出 MusicXML 代码,不要包含任何其他文字。"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/eval_set/clean120")
    ap.add_argument("--sources", default="data/eval_sources")
    ap.add_argument("--out", default="data/astra_kit")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)

    pairs = pair_images(Path(args.images), Path(args.sources))
    # 优先选带力度记号的页,其次音符多的页
    scored = []
    for src, png in pairs:
        try:
            tk, ls = load_toolkit(src)
            flat = flat_from_source(src, tk, ls)
            ndyn = len(dynamics_of(flat))
            nnotes = len(flat.notes)
        except Exception:
            continue
        scored.append((ndyn, nnotes, src, png))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    selected = scored[: args.n]

    index = []
    for ndyn, nnotes, src, png in selected:
        shutil.copy2(png, out / "images" / png.name)
        index.append({"image": png.name, "source": src.name,
                      "source_path": str(src), "truth_dynamics": ndyn,
                      "truth_notes": nnotes})
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    (out / "prompt_template.txt").write_text(PROMPT, encoding="utf-8")
    (out / "README.md").write_text(
        "# 大模型 OMR 对比实验操作步骤\n\n"
        "1. 把 images/ 下的每张图发给目标大模型(如 Astra 6.3),使用 prompt_template.txt 里的提示词;\n"
        "2. 把模型输出的 MusicXML 保存为 results/<同名>.mxl(文件名与图片一致,扩展名 .mxl);\n"
        "3. 运行评分:`python scripts/astra_score.py --kit data/astra_kit`;\n"
        "4. 查看 report.csv / summary.json,与 data/pipeline_pool*/report.csv 的 Audiveris 结果对比。\n\n"
        "注意:模型可能输出非 MusicXML 文本(如解释、代码块标记),保存前请只保留 XML 部分。",
        encoding="utf-8")
    print(f"选入 {len(index)} 页 → {out}")
    print(f"  其中带力度记号 {sum(1 for i in index if i['truth_dynamics'])} 页")


if __name__ == "__main__":
    main()
