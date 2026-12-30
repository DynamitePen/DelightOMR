# VisualListen 项目交接文档(可直接交给 Gemini Antigravity 接手)

你正在接手一个 OMR(光学乐谱识别)研究项目 VisualListen。目标:**把乐谱变成程序可读**(输出 MusicXML + manifest),核心是识别印刷钢琴谱的音符 + 表情记号(力度 p–fff、渐强渐弱 hairpin、速度、演奏法、踏板)。下面是完整现状、代码位置、关键坑和下一步。

## 一、核心边界(不要违反)

1. OMR **止步于音乐家开始产生分歧的地方**(演奏诠释、速度选择、p 等于多少 velocity 都不做);
2. **只记录,不做输出渲染**:核心交付 = MusicXML(权威)+ manifest.json;表现力 MIDI 是可选"默认实现示例";
3. 对齐《Understanding OMR》综述:做 **(A)记谱/排版级恢复**,不做 (B)速度语义;
4. 代码风格干净、Occam 剃刀(删死代码)。

## 二、环境与路径

- 项目根:`D:\OMR-乐谱识别-项目`
- Python:`D:\OMR-乐谱识别-项目\.venv\Scripts\python.exe`(venv)
- 数据:`D:\omr_data\`(域内数据集)、`D:\OMR-乐谱识别-项目\data\`(评测集/DoReMi)
- 论文:`D:\OMR-乐谱识别-论文资料\`、用户下载目录里两篇综述
- GPU:RTX 5060 Laptop 8GB(CUDA 可用;**1280+yolov8x 会 OOM**,用 640)
- Windows 坑:中文路径 cv2/verovio 会失败;`$env:PYTHONIOENCODING='utf-8'` 必设;DataLoader 用 `workers=0`

## 三、项目结构(关键文件)

- `omr/` 包(31 接口):`io`(verovio 渲染/读图)、`recognize`(识别)、`assembly`(识别→判断两阶段)、`engraving`(ECV 制谱约定变量反演:符干→声部、谱号→角色、对齐→和弦)、`yolo_boost`(零样本检测器 + 字母分组)、`cost_model`(错误代价模型 + 双轨工作点)、`evaluate`(音符/力度/hairpin F1)、`voicing`、`expression`、`priors`
- `training/`:`train.py`(配置驱动,特殊键外全透传 ultralytics)、`configs/*.yaml`、`registry.py`(experiments.json 记录)
- `scripts/`:`doremi_to_yolo159`、`build_domain_det_data.py`(域内数据构建)、`build_domain_det_chunks.py`(分块)、`sweep_gate.py`、`eval_structure_detection.py`、`call_llm_omr.py`、`astra_score.py`、`build_astra_kit.py`
- `docs/`:08(论文材料汇总)、12(ECV 变量体系)、14(代价模型)、15(论文框架)、16(Gemini 训练优化)、13(研究纲领)

## 四、当前最佳结果(力度检测)

同域字形测试集:`data/glyph_testset/boxes.json`(22 页 / 114 个力度字形)

| 阶段 | 位置 F1 | P | R |
|---|---|---|---|
| 零样本 YOLOv8x_Symbols | 0.571 | 0.40 | 0.98 |
| 159 保头微调(Gemini 优化版) | **0.896** | 0.925 | 0.868 |

- 最佳检查点:`data/runs/visuallisten_domain_159_best.pt`(epoch3, 评测 conf=0.03)
- 训练配置:`training/configs/visuallisten_domain_159_ft_v2.yaml`
- 评测方式:`omr.yolo_boost._group_letter_dynamics` 把字母组组合成字形 → 中心距 100px 内 + 位置匹配

## 五、关键坑(接手必读,都是踩过的)

1. **头重建灾难性遗忘**:ultralytics 在 nc 变化时会重建整个检测头。零样本模型是 159 类,若用 6 类数据微调会丢光预训练能力(召回 98%→8%)。**解法:训练数据用完整 159 类词表**(`D:\omr_data\domain_det_159`,153 类空,只有力度字母 118-123 有标注)。
2. **epoch3 峰值 + warmup**:`warmup_epochs=3.0` 默认导致 epoch3 是"有效 lr 很小"的时刻,过后冲坏特征 → **warmup=1 + freeze=10 + lr0=1e-4 + cos_lr** 锁峰值。
3. **fliplr/mosaic 必关**:水平翻转把 p 翻成 q、f/s/z/r 镜像乱码;mosaic 破坏小字母。
4. **save_period=1**:每轮存权重,用位置 F1 挑最优(只存 best/last 会丢 epoch3 峰值)。
5. 力度"值"识别(位置+值)天花板 F1≈0.46,瓶颈是 s/z/r 字母在训练数据里几乎为 0(sfz 被读成 fz)。
6. 附点(augmentationDot)/三连音(tuplet)零样本检测召回≈0%(高代价符号恰是最盲的)。
7. Verovio SVG 只有 dynamics 是 `<use>` 带 xml:id 联动;note/clef/hairpin 是内联 path,无像素真值可提取。

## 六、下一步(按优先级)

1. **扩数据**(正在做):用 `build_domain_det_chunks.py` 渲染 OpenScore 出域内标注页。当前 893 页,目标数千页。**加速器:resvg-py 已装好并验证可用**(`resvg_py.svg_to_bytes(svg)` → RGBA PNG,背景透明需合成白底),比浏览器逐页 spawn 快 ~100 倍,可改写 `build_domain_det_data.py` 用 resvg 替代浏览器。
2. **更大数据重训**:合并数千页 → 用 §四 的 Gemini 方案(640/freeze10/lr1e-4/关fliplr+mosaic)重训 → 同域扫 F1。
3. **论文整合**:见 docs/15 论文框架 + docs/08 材料汇总;两篇综述对齐在 docs/08 §0。
4. **LLM OMR 对比**:`call_llm_omr.py`(OpenAI/Gemini/Anthropic)+ `astra_score.py`,gemini key 在 `.gemini_key`(用户令牌,有 geo 限制需代理)。

## 七、数据位置

- 域内检测数据(力度字母):`D:\omr_data\domain_det_159`(893 页,159 词表)、`domain_det_893`(6 类)、`domain_det_scale`(正在扩)
- 域内字形裁剪:`D:\OMR-乐谱识别-项目\data\dyn_cls_domain`(458)、`dyn_cls_all`(1662)
- 评测集:`data/glyph_testset`(22 页力度真值)、`data/eval_set/clean120`(渲染谱)
- DoReMi:`data/DoReMi/DoReMi_v1`(5,218 页全标注)
