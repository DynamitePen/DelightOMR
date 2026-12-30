# CODE_GUIDE · 代码导读(供人工阅读)

> 本文件随代码同步维护。用途:让能读懂 Python 的人 10 分钟内理解整个项目的代码结构、数据流和运行方式。
> 更新:2026-12-29 · 项目根:`D:\OMR-乐谱识别-项目`

## 0. 代码规范 + 剃刀原则(约定,写代码前先读)

- **单一职责**:一个模块只做一件事;omr/ 按作用分组(io/recognize/expression/cv/boost/evaluate/…),勿再往已超载的模块塞职责。
- **剃刀(奥卡姆)**:优先删而非加——死代码、被取代的脚本、重复实现一律移除或标注;
  新功能先问"能否并入现有模块",而非新开文件。
- **可复现优先**:训练/评测全部配置驱动(training/configs/*.yaml),实验留档 experiments.json,禁止把超参写死在正文。
- **命名一致**:训练产物统一 `visuallisten_*`;数据版本名统一 `doremi_*`;内部包名 `omr` 保持(对外品牌 VisualListen)。
- **边界声明**(范围,勿越界):①OMR 止步于音乐家产生分歧处;②只记录不做输出(输出 C 端客制化)。
  渲染/演奏级内容保留为"默认实现示例",不投入新工作。

## 1. 一句话架构

```
符号源(kern/XML,带表情真值) ──render_scores──▶ 谱面 PNG ──Audiveris──▶ MusicXML(.mxl)
                                                                        │
                                            ┌─────────── 表情渲染器 expressive_midi ──▶ 带 velocity/tempo 的 MIDI
                                            │
                                            └─────────── 评测 evaluate(对真值)──▶ F1 / MAE / r ──▶ report.md
   可选外挂:CV 补检(cv_dynamics + cv_boost)── 把 Audiveris 漏检的力度/hairpin 注入 .mxl
```

**分层**(详见 [docs/05-项目架构设计.md](docs/05-项目架构设计.md)):
L1 数据(render_scores)→ L2 识别(Audiveris,cli.py 封装)→ L3 表情语义(expressive_midi)→
L4 导出(expressive_midi 写 MIDI)→ L5 评测(evaluate)→ L6 交互(serve,未实现)。

## 1. 入口:cli.py(所有操作一个命令)

| 子命令 | 干什么 | 背后调用 |
|---|---|---|
| `doctor` | 环境自检(7 项) | 直接检查文件/子进程 |
| `recognize <图像/目录>` | 识别→表情 MIDI + results.json | run_audiveris → expressive_midi |
| `render <符号源>` | 渲染谱面图像 | scripts/render_scores.py |
| `eval` | 冻结评测集跑指标 | scripts/evaluate.py |
| `pipeline` | 全流程实验闭环 + 报告 | scripts/pipeline.py → make_report.py |
| `serve` | Web 工作台(未实现) | — |

**关键实现细节(读代码时注意)**:
- `_env()`:Audiveris 是 Java 程序,默认要写 `%APPDATA%`(沙箱/权限受限),所以把
  `APPDATA/LOCALAPPDATA/TESSDATA_PREFIX` 重定向到 `tools\appdata` 与 `tools\tessdata`;
  再用 `-Duser.home`、`-Djava.io.tmpdir` 和显式 classpath 直接调 `runtime\bin\java.exe`。
- `PYTHON = ROOT/.venv/Scripts/python.exe`:所有内部脚本统一用这个解释器。

## 2. 各脚本干什么(按数据流顺序读)

### scripts/render_scores.py — L1 渲染
- `ensure_ascii(p)`:**重要坑**。Verovio(C++)和 cv2 打不开含中文的路径(D 盘目录名含中文),
  所以非 ASCII 路径一律复制到临时 ASCII 目录再加载。
- 流程:`verovio.toolkit()` → `setResourcePath(包内字体)` → `loadFile`(失败则 music21 归一化重导出)→
  `renderToSVG` → Edge/Chrome 无头截图转 PNG(`--no-sandbox` 必需,唯一 profile 防锁)。
- `degrade()`:Camera-PrIMuS 风格退化(对比度/噪声/模糊/旋转/透视),用于造相机版评测集。

### 乐理层(2026-12-29 新增,论文核心)
- `omr/italian.py`:**意大利语术语语义层**——17 速度词 × 12 修饰词(可组合:"Molto allegro"→152)
  × 30 表情词(力度偏移+连奏)× 14 速度变化词;`interpret_italian(text)`。
  已接入 parse_header 与 collect_tempo_marks(修复"速度词从未进 MIDI tempo map"的 gap)。
- `omr/dynamics_vocab.py`:**力度记号权威词典**——pppp–ffff、sf/fp 族(spike+回落语义)、
  修饰词(più f=等级+1、sub. p=阶梯)、渐变文字(morendo 类渐弱×渐慢)、踏板/弱音器;
  `interpret_dynamic_text()` + `velocity_for()`;collect_dynamics 双路扫描(Dynamic + TextExpression)。
- `omr/priors.py`:**乐理先验渲染层**——P1–P11(走向/大跳/重复音/律动/弱起/切分/连线/
  长音/句尾/升降号/织体)+ A3 声部金字塔;`apply_priors(flat, profile, score)` 返回
  {id(note): delta};与 ODF 同源,默认关闭可消融。
- `omr/voicing.py`:显式 Voice 容器分组(MusicXML `<voice>` → music21 Voice 容器,不在 Note 上!)
  + 隐式声部分离(逐时刻最小总位移层匹配);已知失败:声部交叉/同度/低音大跳。
- `omr/score.py`:**ODF 综合力度评分**——linear/poly2/log × 权重集组合;子指标在
  `omr/evaluate.py: relative_dynamics_metrics`(spearman_r/dir_consistency/hairpin_mono_rate/jump rates)。
- `omr/yolo_boost.py`:**训练检测器补检接入**——与 omr.boost 同接口的 YOLO 实现,
  渐强渐弱起终点按水平带 ±60px 配对;训练出 best.pt 即可替换模板补检。

### cli.py 的 run_audiveris — L2 识别(复用)
- 调 Audiveris `-batch -transcribe -export -output <dir> <png>`,输出 `.mxl`。
- Audiveris 5.7 已内置 Tesseract 5.5.1;`tools\tessdata\eng.traineddata` 是 OCR 语言包。

### scripts/expressive_midi.py — L3/L4 表情渲染(核心原创代码)
- 常量:`DYNAMIC_LEVELS`(pppp…ffff→0–9 级)、`LEVEL_VELOCITY`(25…127)、`TEMPO_WORDS`(Allegro=132…)。
- `collect_dynamics / collect_wedges`:从 music21 扁平流抽力度记号与渐强渐弱
  (**music21 v10 类名是 `Dynamic`,不是 `Dynamics`**)。
- `velocity_profile(dyn, wedges, total)`:整个文件的核心——构建"分段线性 velocity 曲线"函数:
  - 力度记号给常量段;hairpin 找起点力度与终点力度(取下一个记号,缺省 ±2 级),线性插值;
  - 返回 `profile(offset)->velocity`,每个音符按 onset 查值。
- 修饰:staccato 时值×0.5、accent velocity+8、tenuto +2、slur 时值×1.125(legato)。
- tempo:节拍记号优先;词表兜底;rit./accel. 按 ×0.7/×1.3 插 `MetronomeMark` 到小节。

### scripts/evaluate.py — L5 评测协议(原创)
- **多页对齐**:`measure_page_map()` 用 Verovio `getPageWithElement(xmlId)` 反查每个小节在哪页,
  真值只取当前页的小节/表情——这是评测准不准的关键。
- 指标:`note_f1`(音高相等 + onset±0.5 拍)、`dyn_f1`(值相等 + onset±0.5 拍)、
  hairpin 计数、`velocity MAE` 与 `Pearson r`(matched 音符上,对比"平板 MIDI 基线 velocity=80")。

### scripts/pipeline.py + make_report.py — 实验闭环
- 每页:`render(300DPI) → evaluate_pair(内含 Audiveris) → expressive_midi` → 一行 CSV。
- 汇总 summary.json → make_report 生成 **report.md + report_chart.png**(可读报告)。

### scripts/cv_dynamics.py + cv_boost.py — 补检外挂(原创,零训练)
- `imread_gray()`:cv2.imread 不支持中文路径 → np.fromfile + imdecode。
- `extract_dynamic_templates.py` 用 DoReMi 标注**自动裁剪**力度字形模板(数据驱动,不是人工造);
- `detect_dynamics()`:多尺度 `matchTemplate(TM_CCOEFF_NORMED)` + NMS + **谱表位置先验**
  (力度记号中心须在某谱表带下方 150px 内——压制符干/符杠假阳性)。
- `detect_hairpins()`:方向性形态学闭运算(±4° 线形核)桥接斜线 → 连通域配对 → 方向由
  "左端两线上下关系"判定(↗ 在下 = crescendo)。
- `cv_boost.py`:检测框 x 比例 → 全曲时长 → 最近音符拍位;该拍位 ±0.5 拍无同类记号才注入
  `Dynamic/DynamicWedge` 到 .mxl(music21),导出补检版。
- **v0.1 实测**:力度模板匹配召回 100%(3/3 标注);假阳性仍需收紧(阈值/多页 x→拍位映射近似)。

### scripts/vrutils.py — Verovio 中文路径兜底(重要)
- **根因**:Verovio(C++)打不开含中文的路径。项目在 `D:\OMR-乐谱识别-项目`,venv 里的
  `verovio/data`(Leipzig 字体)整条路径含中文 → 字体加载失败 → 所有渲染报
  "font resources are not available"。cv2.imread 同样不支持中文路径。
- `make_toolkit(scale)`:创建配好字体的 toolkit(首次把字体目录复制到 ASCII 临时目录缓存);
- `ensure_ascii(p)`:文件路径兜底;所有脚本统一从这里拿 toolkit。
- 经验:以后凡是 C++ 库(OpenCV 的 imread、Verovio)一律先过这里的兜底。

### scripts/serve_web.py — Web 工作台 v1(L6 交互)
- FastAPI,单页 HTML(内嵌):上传/拍照 → `/api/recognize`(Audiveris + 表情渲染)→
  音符表格(可改 pitch/velocity)→ `/api/export` 写回并重导 MIDI → 下载。
- 坑:`music21` 的 MIDI 写出用 `volume.cachedRealized`,显式 velocity 必须同时设
  **`volume.velocityIsRelative = False`** 才是绝对值(否则被动态上下文二次缩放);
  expressive_midi.py 里已同步设置。
- 运行:`cli.py serve --port 8765`,浏览器打开 http://127.0.0.1:8765。

### 模块 1 · 输入统一化(scripts/normalize_input.py)
- PDF → pypdfium2 逐页渲染 300 DPI 灰度 PNG;图像 → 谱线主方向检测 + 自动纠偏。
- 已实测:PNG→PDF→标准化→识别 全链路通;PDF 链引入的 1.88° 倾斜被正确检出纠正。
- 目标:照片/扫描/PDF 各种输入都归一成"标准谱面页",劣质图像鲁棒性在此层逐步加。

### scripts/package_score.py — 全量音乐信息清单 + 电子乐谱预览
- `inventory(mxl)`:manifest.json(乐器/小节/音符/休止/力度/渐强渐弱/tempo/拍号/调号/
  发音法/连音/踏板)——"识别出的一切音乐信息"的存储清单;
- `preview(mxl)`:Verovio 把 MusicXML 渲染回电子乐谱(SVG/PNG)——证明存储可还原。
- 存储格式 = MusicXML:以后任何时候都能转 MIDI(expressive_midi)或打印乐谱。

### scripts/bootstrap_templates.py — 同域力度模板自举(零训练)
- 用 Verovio 的 MEI↔SVG xml:id 关联,从渲染页按精确坐标裁剪力度字形(谱线行先白掉),
  生成与评测图像同域的模板;114 张/8 值。补检假阳性 223→8,位置 6/6(值分类待调)。

### 数据脚本
| 脚本 | 用途 |
|---|---|
| download_piano_corpus.py | 下载 16 个 KernScores 键盘仓库 + OpenScore Lieder → data/corpus |
| build_eval_pool.py | 从语料筛"带表情记号的乐谱"建评测池 |
| inspect_doremi.py | DoReMi 94 类统计(5,218 页/466,689 对象) |
| doremi_to_yolo.py | DoReMi→YOLO 检测格式(备用:将来若训练小模型) |
| fetch_classical_sources.py | 早先的 kern 源下载(已被 corpus 版取代,保留) |

## 3. 五分钟跑一遍(按顺序)

```bash
cd D:\OMR-乐谱识别-项目

# 0) 环境自检(应七项全绿)
.venv\Scripts\python.exe cli.py doctor

# 1) 单张谱面 → 表情 MIDI(最直观)
.venv\Scripts\python.exe cli.py recognize 某谱面.png --out data/demo

# 2) 渲染评测集(符号源 → 300DPI 图像)
.venv\Scripts\python.exe cli.py render data\eval_sources --scale 120 --out data\render_demo

# 3) 全流程实验闭环(渲染→识别→表情MIDI→自动评测→report.md)
.venv\Scripts\python.exe cli.py pipeline --sources data\eval_pool --scale 120 --out data\pipeline_pool2
#    加 --cv-boost 会为每页追加"补检前后"对比列(dyn_f1_boost / velocity_mae_expressive_boost)

# 4) CV 补检单页演示
.venv\Scripts\python.exe scripts\cv_dynamics.py --image 某页.png --out det.json

# 5) Web 工作台(上传→识别→表格修正→导出 MIDI)
.venv\Scripts\python.exe cli.py serve --port 8765   # 浏览器开 http://127.0.0.1:8765
```

产物位置:每页的 `png/ mxl/ midi/` + `report.csv + summary.json + report.md + report_chart.png`。

## 4. 目录速查

```
omr/                 核心包(按作用分组,公共接口见 omr/__init__.py)
  io.py              中文路径兜底、图像读取、Verovio toolkit 工厂、SVG→PNG
  recognize.py       识别层:Audiveris 封装
  expression.py      表情渲染核心:velocity 曲线 / tempo / 发音法修饰
  cv.py              视觉补检:力度模板匹配、hairpin 形态学、谱表条带
  boost.py           补检注入:检测 → 拍位映射 → 写回 MusicXML
  text.py            文字层:页首 OCR + 乐曲信息头解析(BPM/调号/标题)
  inventory.py       全量音乐信息清单 + 电子乐谱预览
  evaluate.py        评测协议:音符F1/力度F1/velocity MAE+r(按页对齐真值)
scripts/             数据管线脚本 + 上述模块的薄 shim(兼容旧调用)
cli.py               命令入口(薄壳,逻辑全在 omr)
data/ tools/ docs/   同前
```

```
data/
  corpus/            1,442 份 kern + 8,703 个 OpenScore 文件(带表情的钢琴谱语料)
  DoReMi/            DoReMi 数据集(力度/发音法/hairpin 标注)
  templates/         CV 力度字形模板(从 DoReMi 自动裁剪)
  eval_sources/      20 个冻结评测源(10 MusicXML + 10 kern)
  eval_set/          渲染的评测图像(clean60/camera60 等)
  eval_pool/         24 首带表情乐谱(扩充评测池)
  pipeline_*/        各次实验输出(报告在这里)
tools/
  audiveris_extract/ Audiveris 5.7 便携解包(自带 JRE)
  tessdata/          OCR 语言包
  appdata/           重定向的 Audiveris 配置
docs/                01–05 规划文档
```

## 5. 已知限制(v0.1,诚实清单)

1. 识别层 = Audiveris:对现代排版/复杂和声(如 Mikrokosmos 双调性)音符 F1 低;
2. CV 补检的 x→拍位映射按整页比例(多系统页近似);hairpin 终点取下一记号或 +4 拍;
3. 力度→velocity 是规则映射(确定性、可解释),不含 rubato/演奏级 nuance;
4. 踏板 CC64、tempo 词 OCR 尚未接入(数据与方案已备);
5. .omr 保存报错(Audiveris 在受限环境写 zipfs 失败)——不影响 .mxl 输出;
6. Web 修正里带发音法(accent 等)的音符改 velocity 会有 ±5 左右偏移(music21 的
   volumeShift 叠加),v2 处理。
