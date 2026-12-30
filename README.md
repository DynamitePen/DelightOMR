# VisualListen — 把乐谱变成程序可读(OMR)

**一句话目标**:把乐谱(图像/PDF/照片)变成**程序可读的结构化记录**,并量化这个记录的准确度。

**两条边界声明**(范围决定,2026-12-29):
1. **OMR 止步于音乐家开始产生分歧的地方**——拉多快、哪拍拖慢、p 弹多轻,是艺术诠释,
   无唯一答案,不在本项目范围;
2. **只记录,不做输出**——核心交付 = MusicXML(谱面语义)+ manifest.json(查询语义);
   表情 MIDI/velocity 渲染等输出由 C 端客制化,本项目只保留"忠实默认实现"作示例,不再投入。

**定义锚点**(Calvo-Zaragoza 等,《Understanding OMR》,ACM Computing Surveys 2020):
OMR 的"读"有两种解读——(A) **记谱/排版级恢复**(engraving 选了哪些元素、如何布局,
输出 MusicXML/MEI)与 (B) **语义级恢复**(pitch/velocity/onset/duration,输出 MIDI)。
本项目主攻 **(A)**:因为 (A) 严格包含 (B)——有完整记谱则 pitch/onset/duration 可无歧义
推导,反之 MIDI 会丢失声部/连线/大谱表/布局;且 velocity 数值属诠释,不在 (A) 也不在
"无歧义信息"内,归 C 端。评测因此是 **记谱级保真度**(音符 F1 / 力度记号 F1 /
hairpin 方向·跨度 F1 / 结构 F1),而非语义级 velocity 误差。

**"程序可读"的两层记录**(每张谱子输出两层,层层互补):

| 层 | 格式 | 程序读到什么 |
|---|---|---|
| 谱面语义 | **MusicXML** | 音符/休止/力度记号/渐强渐弱/发音法/tempo/调号拍号——乐谱"写了什么" |
| 查询语义 | **manifest.json** | 全量信息清单(乐器/小节/各类记号计数/score_info)——程序直接可查可统计 |

> 演奏语义(MIDI/velocity)已移出核心范围:输出由 C 端客制化,本项目保留确定性默认实现作示例。

下游任何程序(打谱软件、AI 音乐模型、检索系统、音乐学分析)从记录层接入;评测协议衡量的就是"记录与真值的偏差"——**记录保真度**(音符 F1 / 力度 F1 / hairpin 方向·跨度 F1 / 谱面级 ODF)。

**路线**:三模块结构(详见 [04-零训练管线与代码改进计划](docs/04-零训练管线与代码改进计划.md)与 [05-项目架构设计](docs/05-项目架构设计.md)):

1. **输入统一化**:PDF/照片/扫描件 → 标准化谱面页(300 DPI、灰度、自动纠偏)→ `scripts/normalize_input.py`
2. **数据识别(核心)**:识别节拍/调号/tempo/音符/休止符/装饰记号/力度/渐强渐弱 → MusicXML 全量记录(manifest 清单可查);补检外挂补漏检的表情记号;将来可整体换更小更好的模型,接口不变
3. **记录交付**:MusicXML + manifest.json 为最终交付;C 端按需客制化输出

## 文档索引

- [01-文献与开源项目清单](docs/01-文献与开源项目清单.md) — 开源项目、论文链接、检索渠道、精读顺序
- [02-技术方案](docs/02-技术方案.md) — 架构、数据、评测协议、里程碑、风险
- [03-表情扩展与产品规划](docs/03-表情扩展与产品规划.md) — 表情记号分类学、古典乐谱数据来源、Web 产品与在线修正设计、AI 音乐生成价值叙事
- [04-零训练管线与代码改进计划](docs/04-零训练管线与代码改进计划.md) — **当前执行路线**:不本地训练模型,复用 Audiveris/预训练 OCR + 自研表情渲染与补检
- [05-项目架构设计](docs/05-项目架构设计.md) — 自主设计的六层架构、模块接口约定、测试与发布计划
- [CODE_GUIDE.md](CODE_GUIDE.md) — **代码导读**:每个脚本职责、关键函数、数据流、五分钟跑一遍(随代码同步维护)

## 快速开始(三步)

```bash
.venv\Scripts\python.exe cli.py doctor                       # 1. 环境自检(全绿即可用)
.venv\Scripts\python.exe cli.py recognize 谱面.png --out 结果目录  # 2. 识别→表情 MIDI + results.json
.venv\Scripts\python.exe cli.py render 符号源目录 --degrade        # 3. 渲染自建评测集
```

## 开发环境(2026-12-28 实测)

| 项 | 状态 |
|---|---|
| Python | 3.12.16(uv,项目 venv)+ 3.12(TrOMR 独立 venv) |
| Java | Microsoft JDK 21(Audiveris 需要) |
| GPU | NVIDIA RTX 5060 Laptop GPU,8 GB VRAM |
| 依赖 | torch 2.11+cu128 / music21 / verovio / rapidocr / fastapi 等已装 |

## 当前基线数字(2026-12-28,24 首开源钢琴谱 · 154 页 · 300 DPI 自渲染)

| 指标 | 数值 | 说明 |
|---|---|---|
| 音符 F1(均值) | 0.222 | 识别层 = Audiveris(零训练复用) |
| 力度记号 F1(均值) | 0.083 | 识别层漏检多,CV 补检的主战场 |
| velocity MAE · 平板 MIDI 基线 | 11.12 | 现有工具默认行为(velocity 恒 80) |
| velocity MAE · 表情渲染(本项目) | **6.44**(-42%) | 表情渲染器的量化收益 |
| velocity Pearson r | 0.625 | 渲染曲线与真值曲线相关 |

> 满分案例:贝多芬四重奏某页 note_f1=0.94、dyn_f1=0.94、velocity MAE 37→0.09;巴赫平均律某页 note_f1=1.0。
> 评测协议修复过程见 pool5→pool6 对比:note_f1 0.098→0.222(拍移对齐修复了被低估的指标)。
> 对比矩阵:Audiveris ✅ 全量数字 · TrOMR(网易权重)✅ 本地跑通、系统裁剪公平对比进行中 · 大模型(输入包+评分就绪,待 API)。

## 里程碑(3 个月,零训练路线)

1. **W1–3**:跑通 Audiveris 本地批量识别;古典 kern 源 + 自渲染评测集;预训练 OCR 识别 tempo 词
2. **W4–7**:力度/hairpin CV 补检模块 + 融合;表情渲染器 v1(velocity/tempo/articulation/pedal)
3. **W8–10**:dynamics-aware 评测 + 对比实验(Audiveris 原始 vs +渲染/补检)
4. **W11–12**:Web 修正原型 v1(上传→识别→修正→导出)

> 可选升级(默认不做):真实扫描件精度不达标时,用 DoReMi→YOLO 数据微调 RT-DETR-s 替换补检模块。

## 数据管线脚本(scripts/)

| 脚本 | 用途 |
|---|---|
| `inspect_doremi.py` | 解析 DoReMi 元数据 XML,统计类别频率并核对表情相关类别 |
| `doremi_to_yolo.py` | DoReMi XML 标注 → YOLO 检测格式(classes.txt + train/val.txt,可 `--expression-only` 过滤) |
| `resize_dataset.py` | 数据集图像多进程压缩(300DPI→1280px JPEG,训练提速) |
| `train_doremi.py` | 第二部分训练:ultralytics 检测器微调(yolo11s 基线 → RT-DETR-s 对比) |
| `val_doremi_classes.py` | 训练后逐类验证(力度/渐强渐弱单独 mAP50) |
| `render_scores.py` | Verovio 批量渲染 MusicXML/MEI/kern → PNG,可 `--degrade` 做 Camera-PrIMuS 风格退化 |
| `fetch_classical_sources.py` | 下载 humdrum-data / OpenScore Lieder 古典乐谱符号源 |
| `boost_eval.py` / `yolo_boost_eval.py` | 补检全量评测(模板版 / 训练检测器版,同协议) |
| `odf_ablation.py` | ODF 综合分组合形式 × 权重消融 |
| `hairpin_subset.py` | 筛选含真值渐强渐弱的页面(hairpin_mono_rate 数据子集) |
| `tromr_eval.py` / `tromr_excerpt_eval.py` | TrOMR 对比(整页 / verovio select 摘录) |
| `build_astra_kit.py` / `astra_score.py` / `call_llm_omr.py` | 大模型三方对比:输入包 / 同协议评分 / API 统一调用 |
| `smoke_test.py` | 安装后环境冒烟测试(torch CUDA / ultralytics / music21 / verovio) |

## 核心包(omr/,按作用分组)

| 模块 | 职责 |
|---|---|
| `io` / `recognize` / `inventory` | 输入输出与中文路径兼容 / Audiveris 识别 / 全量信息清单 |
| `expression` / `priors` / `italian` / `dynamics_vocab` | 表情渲染核心 / 乐理先验塑形 / 意大利语术语层 / 力度词典 |
| `cv` / `boost` / `yolo_boost` | 视觉补检 / 模板注入 / 训练检测器注入(可替换) |
| `voicing` | 显式(双杆/反杆)与隐式声部分离 |
| `evaluate` / `score` | 评测协议(音符F1/力度F1/velocity MAE/ODF) / ODF 综合分 |

数据目录:`data/`(DoReMi、YOLO 转换产物、渲染评测集、符号源),已加入 .gitignore。
训练产物:`D:\omr_data\`(ASCII 路径数据集)与 `data/runs/`(训练权重)。
