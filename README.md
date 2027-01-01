# DelightOMR — 把乐谱变成程序可读（OMR）

**一句话目标**：把乐谱（图像 / PDF / 照片）变成**程序可读的结构化记录**，并量化这个记录的准确度。

## 边界声明（范围决定）

1. **OMR 止步于音乐家开始产生分歧的地方**——拉多快、哪拍拖慢、`p` 弹多轻，是艺术诠释，无唯一答案，不在本项目范围；
2. **只记录，不做输出**——核心交付 = MusicXML（谱面语义）+ manifest.json（查询语义）；表情 MIDI / velocity 渲染等输出由 C 端客制化，本项目只保留“忠实默认实现”作示例。

## 定义锚点

依据 Calvo-Zaragoza 等《Understanding OMR》（ACM Computing Surveys 2020），OMR 的“读”分两种解读——**(A) 记谱/排版级恢复**（输出 MusicXML/MEI）与 **(B) 语义级恢复**（输出 MIDI）。本项目主攻 **(A)**：有完整记谱则 pitch/onset/duration 可无歧义推导，反之 MIDI 会丢失声部 / 连线 / 大谱表 / 布局；velocity 数值属诠释，归 C 端。评测因此是**记谱级保真度**（音符 F1 / 力度 F1 / hairpin 方向·跨度 F1 / 结构 F1），而非语义级 velocity 误差。

## “程序可读”的两层记录

| 层 | 格式 | 程序读到什么 |
|---|---|---|
| 谱面语义 | **MusicXML** | 音符/休止/力度记号/渐强渐弱/发音法/tempo/调号拍号 |
| 查询语义 | **manifest.json** | 全量信息清单（乐器/小节/各类记号计数/结构） |

## 当前成果（内部评测集）

| 指标 | 数值 | 说明 |
|---|---|---|
| 严格音符 F1 · **Strict v2** | **0.9340** | 音高精确 + 起拍 ≤0.05 拍 + 时值 ≤0.02 拍 |
| 严格音符 F1 · **v2.5-Mega** | **0.9435** | 更大规模模型 |
| 符杠检测 **Beam-OBB** | **97.3%** | 定向框（旋转框）符杠检测 |
| **v3-NeXt2D** 多字体 | **8 字体** | NeXt2D 主干 + 8 种字体多字体训练 |
| **Studio 工作台** | Web | 上传 → 识别 → 修正 → 导出 |

> 严格音符 F1 为 `omr/evaluate_strict.py` 的 `strict_note_f1`（音高 + 起拍 0.05 拍 + 时值 0.02 拍）；另有宽松 `relaxed_note_f1`（音高 + 0.5 拍）与旧版 `omr/evaluate.py` 口径对齐，便于横向对比。

## 架构 / 路线

1. **输入统一化**：PDF / 照片 / 扫描件 → 标准化谱面页（300 DPI、灰度、纠偏）→ `scripts/normalize_input.py`、`omr/render.py`、`omr/vector_pdf.py`
2. **检测 + 重建（核心）**：两级检测（整页低分辨定位谱表/结构 + 系统级高分辨检测小符号）→ `omr/two_stage.py`；制谱几何重建 → `omr/reconstruct.py`（谱线 → 系统/小节 → 谱号/调号/拍号 → 音高/时值/声部 → 表情记号）
3. **记录交付**：MusicXML + manifest.json；`cli.py serve` 启动 **Studio 工作台**（Web 修正 / 导出）

## 快速开始

```bash
.venv\Scripts\python.exe cli.py doctor                        # 环境自检
.venv\Scripts\python.exe cli.py recognize 谱面.png --out 结果目录   # 识别 → MusicXML + manifest
.venv\Scripts\python.exe cli.py serve                          # Studio 工作台
```

## 依赖与安装

见 [`requirements.txt`](requirements.txt)（Python 3.12；torch 建议按 CUDA 版单独装）。

## 模型权重分发

核心模型权重**不进 Git**（共约 625 MB），统一通过 **HuggingFace Hub** 分发。

```bash
# 下载(仓库 DynamitePen/DelightOMR-weights;国内可设 HF_ENDPOINT=https://hf-mirror.com)
python scripts/download_weights.py

# 上传(作者用:huggingface-cli login 后执行)
python scripts/upload_weights.py
```

| 权重 | 大小 | 用途 |
|---|---|---|
| `YOLOv8x_Symbols.pt` | 130.8 MB | 零样本符号检测骨干（159 类） |
| `visuallisten_full159_best.pt` | 130.7 MB | 159 类保头微调检测器 |
| `PRAIG__smt-grandstaff/model.safetensors` | 81.6 MB | SMT ConvNeXt 骨干（MIT） |
| `delightomr_v3_next2d_best.pt` | 76.6 MB | v3-NeXt2D 多字体模型 |
| `delightomr_v25_grand_best.pt` | 68.9 MB | v2.5-Grand |
| `delightomr_v25_mega_best.pt` | 68.9 MB | v2.5-Mega |
| `delightomr_v2_pro_best.pt` | 67.3 MB | v2-Pro |

## 许可证

本项目本体采用 **Apache-2.0**（见 [LICENSE](LICENSE)）。

> ⚠️ **AGPL 依赖声明**：本项目**依赖**（但不修改、不打包）以下 AGPL-3.0 组件——
> [ultralytics / YOLO](https://github.com/ultralytics/ultralytics) 与
> [Audiveris](https://github.com/Audiveris/audiveris)。它们仅作为**外部运行时依赖**被调用，
> 其代码与权重不随本仓库分发（权重经 HuggingFace 单独获取）。
> 使用本项目时，请一并遵守这些上游组件的 AGPL-3.0 许可。

## 上游许可致谢

本项目复用了以下开源成果，特此致谢（具体许可见各上游仓库）：

- **PRAIG SMT / ConvNeXt 权重**（Sheet Music Transformer 检测骨干）—— MIT；
- **SMuFL 开源音乐字体**（Bravura / Leland 等）—— OFL / MIT；
- **Verovio**（谱面渲染引擎）—— LGPL；
- 另依赖 **music21**、**OpenCV** 等（见各自许可）。

## 文档索引

- [`CODE_GUIDE.md`](CODE_GUIDE.md) — 代码导读：模块职责、关键函数、数据流、五分钟跑一遍
- `docs/` — 论文材料（08）、ECV 变量体系（12）、错误代价模型（14）、论文框架（15）、从零讲代码（18）等

## 数据说明

`data/glyph_testset`、`data/eval_set`、`data/eval_sources`（评测集，小体积）入 Git；训练数据与训练产物、模型权重走外部托管，不入库。
