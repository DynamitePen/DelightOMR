# 19 · 方向调整指令：收窄为「钢琴谱特化」（供当前工作区/agent 立即执行）

> ⚠️ **作业方向调整（2027-01-01 定）**：本项目从「五线谱通用」收窄为
> **钢琴谱（grand staff，高音+低音大谱表）特化**。理由与依据见下，后续数据、
> 系统、评测、论文全部按钢琴口径执行。

## 一、为什么收窄

1. 钢琴大谱表是**结构最规整**的子域（treble+bass 两行、符干方向≈左右手、跨谱表
   音符）——我们「检测+几何重建+ECV」这套确定性方法在这里最能发挥；
2. 语料本就钢琴最重（Chopin 435、Lieder 钢琴声部、Mikrokosmos 等）；
3. LEGATO 2 是通用模型，钢琴不是它的最优域——作者在 issue #2 亲口说
   "training Legato on pure piano data is a good direction"；
4. 领域特化是在 8GB 单卡条件下**唯一可能超过通用 SOTA** 的路线；
5. 应用价值最直接（钢琴谱是 OMR 最大场景）。

## 二、新定位（写论文用这一句）

> **钢琴谱的结构级 OMR**：MusicXML 原生输出 + 表情记号（力度/hairpin/演奏法）+
> 级联代价评测（漏升降号 ≫ 漏符干），重点做「记谱/排版级保真」而非语义级 MIDI。

## 三、新靶子（对 LEGATO 2）

- **钢琴专项 OMR-NED**：LEGATO 2 在 IMSLP Piano Scores（32 页）上是 **36.6**，
  这是我们第一个要逼近/超过的数字；
- 结构级指标（它没有）：谱号正确率 / 声部数（必须 treble+bass）/ 大谱表分组 /
  标题 CER / 占位符幻觉率；
- 表情指标（它没单独测）：力度/hairpin 位置+值 F1。

## 四、数据（按钢琴口径）

- [ ] 下载 PDMX-Synth（https://huggingface.co/datasets/guangyangmusic/PDMX-Synth，
      238k image-ABC 对）→ 筛出**钢琴子集**（按 instrument 字段筛 piano）；
- [ ] 复用 `D:\omr_data\clean\` 里 3400 份中的**钢琴部分**（Chopin、Lieder 钢琴
      声部、Mikrokosmos 等）；
- [ ] 多渲染器增强：同一 MusicXML 用 Verovio / LilyPond / MuseScore 渲染多风格
      图 + 多字体（现有 8 字体 → 扩 20+），打 LEGATO 2 的"分布偏移"命门；
- [ ] 注意 #7 的坑：xml2abc 转换前后渲染不一致。

## 五、系统（钢琴专用规则）

- [ ] grand staff 专用 ECV：两行谱（treble+bass）、符干方向→左右手声部、
      跨谱表音符归属、和弦竖直对齐；
- [ ] 复现并量化 LEGATO 2 的结构错误：钢琴大谱表被标成 4×treble、标题读错
      （我们已复现，见 Mikrokosmos No.144 p.2）；
- [ ] 级联量化实验：一个谱号错 = 低音声部 N 个音符全错（补它论文 §I 承认
      没做的"误差传播量化"）；
- [ ] 验证器/纠错器：拍数守恒、音域、声部/谱号一致性（大谱表必须 treble+bass），
      用于「我们 + LEGATO 2 > 单独 LEGATO 2」的证明。

## 六、评测

- [ ] 钢琴专用评测集（结构 F1 + 表情 F1 + OMR-NED）；
- [ ] 与 LEGATO 2 同基准对比：IMSLP Piano 32 页（用其 eval 管线，musicdiff fork
      + music21 9.9.1 + MuseScore 3.6.2，建议 WSL/Linux）；
- [ ] 环境已备：权重 `D:\omr_data\downloads\legato-2`、venv
      `D:\omr_data\venvs\legato`（torch 2.11+cu128 / transformers 4.54.0）、
      代码 `D:\omr_data\downloads\legato_repo`。

## 七、论文素材（已可引用）

- #10：干净谱最常错 = 拍号位置、小节完整性；merge_abc 静默丢系统；虚线失控；
- #11：解码删 J/W/Y/Z/j/♭，且评测同样解码 → 这些错误未被计入 OMR-NED；
- #2 作者原话：纯钢琴数据是好方向；未与 Audiveris 对比（空白）；
- 我们复现：4×treble、`T: 2`。

## 八、待办（作者沟通）

- [ ] 发邮件（文案已备，见本轮对话）：问结构级保真是否值得单独评测 + 项目是否
      继续推进。
