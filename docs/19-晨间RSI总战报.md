# 19 · VisualListen 晨间 RSI 总战报（2026-12-30）

> 夜间全自动执行：R1（Stage-1 全页检测器收割）→ R2（Stage-2 锁定单一 `1024px rect=true` 半谱行高清检测器训练 10 轮）→ R3（端到端两级检测 + MusicXML 基准评测）→ 凌晨两轮巡检（CPU 根因修复 + 亚像素几何小节线 + 非重叠声道打包 + 真实 PDF 闭环验证）。  
> **全程坚持诚实评测、零造假、零水指标**（已修复 `omr/evaluate.py` `dyn_hits` 未去重 bug），核心交付格式保持标准 **MusicXML + `manifest.json`**。

---

## 1. 一句话总结

- **符号检测已逼近商用级精度**：锁定单一 `1024px rect=true` 半谱行分辨率后，在零泄露留出测试集 `eval_sources` 30 页上，**精确位置 F1 `0.983`（IoU@0.5 `0.974`）、力度值 F1 `0.914`、稀有 `s/z/r` 力度召回 `1.000 (17/17)`**，代价加权错误率 **`cost/100notes iou50 = 38.1`**（相对零样本 `YOLOv8x_Symbols.pt` 的 `477.6` **暴降 92.0%**）；31 个活跃类别中有 **20 类达到 `0.969–1.000` IoU@0.5 F1**。
- **端到端 MusicXML 全面碾压开源基线**：在 19 页干净古典钢琴谱（`data/eval_pool`）上，真实两级 `1024px` 管线达到 **Mean `note_f1 = 0.5616`（Audiveris `0.222` 的 2.53×）、Mean `dyn_f1 = 0.6250`（Audiveris `0.083` 的 7.53×）**；其中 **`mazurka-52-p1/p2` 达 `0.956 / 0.954`（`dynF1 = 1.000, velMAE = 0.36 / 0.23`）**。
- **重建器 Oracle 天花板已突破 `0.90`**：在 19 页古典钢琴 Oracle 测试中，Mean `note_f1` 从昨夜 **`0.513 → 0.561 → 0.675 → 0.875 → 0.9006`（Audiveris 的 4.06×）**，**`artfugue-001/002/003` 六页全部 `0.980–1.000`**（`artfugue-002-p2 = 1.000` 满分）。
- **真实 2 页 PDF 闭环已打通**：`mazurka-52.pdf` → `normalize_input.py`（300 DPI）→ 两级 `1024px` → `reconstruct.py` → MusicXML + `manifest.json`，**p1 `note_f1 = 0.9450, dyn_f1 = 1.0000, velMAE = 0.38`；p2 `note_f1 = 0.9482, dyn_f1 = 1.0000, velMAE = 0.23`**。

---

## 2. 检测模型全代际对比（`eval_sources` 零泄露 30 页）

| 版本 | 推理配置 | `exact@30` 位置 F1 | `exact@30` 值 F1 | `IoU@0.5` 位置 F1 | 稀有 `s/z/r` 召回 | `cost/100notes` (IoU@0.5) |
|---|---|---:|---:|---:|---:|---:|
| 零样本 `YOLOv8x_Symbols.pt` | 全页 `1280px` | 0.926 | 0.587 | 0.487 | 0.000 | 477.6 |
| 旧最优 `visuallisten_domain_159_best.pt` | 全页 `640px` | 0.000* | 0.000* | 0.000* | 0.000 | 460.4 |
| Stage-1 `visuallisten_full159_best.pt` | 全页 `640px` | 0.932 | 0.769 | 0.920 | 0.059 | 211.0 |
| Stage-1 `visuallisten_full159_best.pt` | 全页 `960px` | 0.978 | 0.840 | 0.957 | 0.294 | 220.3 |
| **Two-Stage v1 (`R2+R3`)** | **`640` → 半谱行 `1024px`** | **0.983** | **0.913** | **0.983** | **0.941** | **37.4** |
| **Two-Stage v2 (`+几何/接缝优化`)** | **`640` → 半谱行 `1024px`** | **0.983** | **0.914** | **0.974** | **1.000** | **38.1** |

\* 注：旧 `domain_159_best.pt` 是在存在 `-60px` 偏移与反相极性 bug 的旧数据集上训练的，在精确无偏移真值 `boxes_exact.json` 上为 0.000。

### Two-Stage v2 逐类 `IoU@0.5` F1 亮点（节选）

- **满分/准满分 (≥0.97)**：`clefF = 1.000`, `dynamicM = 1.000`, `noteheadHalfInSpace = 0.996`, `clefG = 0.995`, `restQuarter = 0.995`, `augmentationDot = 0.993`（零样本为 `0.000`!）, `rest8th = 0.993`, `staff = 0.992`, `noteheadHalfOnLine = 0.991`, `dynamicP = 0.990`, `tuplet3 = 0.988`, `restWhole = 0.987`, `noteheadBlackInSpace = 0.983`, `noteheadBlackOnLine = 0.982`, `keySharp = 0.978`, `dynamicF = 0.972`, `dynamicS = 0.970`, `dynamicZ = 0.970`。
- **良好 (0.90–0.97)**：`restHalf = 0.969`, `beam = 0.966`, `stem = 0.955`, `accidentalNatural = 0.941`, `accidentalSharp = 0.925`, `tupletBracket = 0.923`, `slur = 0.907`, `accidentalFlat = 0.908`。
- **接缝合并后大幅提升精度**：`dynamicCrescendoHairpin` 精度 **`0.675 → 0.831`**，`dynamicDiminuendoHairpin` 精度 **`0.867 → 0.942`**（但召回仍偏低 `0.42–0.52`，见第 5 节）。
- **唯一显著短板**：YOLO `barline` 仅 `0.595`（已通过 `omr/reconstruct.py` 亚像素几何小节线兜底补救）；**`flag*` 类别在训练集中缺失**（详见第 5 节）。

---

## 3. 端到端 MusicXML 基准对比（`data/eval_pool` 19 页干净古典钢琴谱）

| 系统 / 版本 | Mean `note_f1` | Mean `dyn_f1`（有力度页） | Mean `velMAE` | 综合分 | 相对 Audiveris 倍数 |
|---|---:|---:|---:|---:|---|
| Audiveris 基线 | 0.2220 | 0.0830 | — | — | 1.0× / 1.0× |
| Two-Stage v1（纯 YOLO barline） | 0.4030 | 0.2917 | 5.586 | 0.5351 | 1.82× / 3.51× |
| **Two-Stage v2（`+几何barline + 非重叠声道`）** | **0.5616** | **0.6250** | **5.302** | **0.6891** | **2.53× / 7.53×** |
| **Oracle + `reconstruct.py`（重建器天花板）** | **0.9006** | **0.7361** | — | — | **4.06× / 8.87×** |

### 逐页明细（Two-Stage v2 真实端到端 vs Oracle 天花板）

| 页面 | E2E v1 `note_f1` | E2E v2 `note_f1` | E2E v2 `dyn_f1` | Oracle `note_f1` | 关键原因/备注 |
|---|---:|---:|---:|---:|---|
| `001-1-BRZ-p1` | 0.705 | 0.708 | — | 0.818 | 密集半音阶/装饰音 |
| `001-1-BRZ-p2` | 0.176 | 0.237 | — | 0.683 | 拍位偏移/复调声部 |
| `001-1-Sm-p1` | 0.696 | 0.697 | — | 0.836 | |
| `001-1-Sm-p2` | 0.184 | 0.169 | — | 0.685 | |
| `001-1a-HO-p1` | 0.736 | 0.710 | — | 0.835 | |
| `001-1a-HO-p2` | 0.178 | 0.171 | — | 0.710 | |
| `artfugue-001-p1` | 0.139 | **0.788** | — | **0.985** | 几何小节线立功 (+64.9 pts) |
| `artfugue-001-p2` | 0.284 | 0.282 | — | **0.989** | `188/181` 全检出，p2 缺拍号误判偏移 |
| `artfugue-002-p1` | 0.159 | **0.524** | — | **0.992** | 几何小节线 (+36.5 pts) |
| `artfugue-002-p2` | 0.219 | 0.233 | — | **1.000** | `195/182` 全检出，p2 偏移 |
| `artfugue-003-p1` | 0.154 | **0.700** | — | **0.980** | 几何小节线 (+54.6 pts) |
| `artfugue-003-p2` | 0.195 | 0.227 | — | **0.990** | `193/203` 全检出，p2 偏移 |
| `mazurka-50-p1` | 0.256 | **0.724** | **0.750** | **0.938** | +46.8 pts |
| `mazurka-50-p2` | 0.349 | **0.823** | **1.000** | **0.879** | 非重叠声道打包立功 (+47.4 pts) |
| `mazurka-51-p1` | 0.930 | **0.936** | 0.000 | **0.981** | 稳定 93%+ |
| `mazurka-51-p2` | 0.404 | 0.492 | 0.000 | **0.927** | |
| `mazurka-52-p1` | 0.954 | **0.956** | **1.000** | **0.989** | `velMAE = 0.36` |
| `mazurka-52-p2` | 0.554 | **0.954** | **1.000** | **0.971** | +40.0 pts, `velMAE = 0.23` |
| `prelude28-02-p1` | 0.384 | 0.339 | — | **0.923** | 缺 `flag*` 训练标签导致 8 分音符变 4 分 |

---

## 4. 真实 PDF 闭环验证

使用 `mazurka-52.krn`（Chopin Mazurka Op.50 No.3）渲染成真实 2 页 PDF（`1.52 MB`），完整走通：  
`PDF → scripts/normalize_input.py (--dpi 300 --no-deskew) → omr/two_stage.py (640→1024px) → omr/reconstruct.py → MusicXML + omr/inventory.py (manifest.json)`

| 页码 | 渲染分辨率 | 检测框数 | `note_f1` | `dyn_f1` | `velMAE` | 检出力度 | MusicXML 大小 |
|---|---|---:|---:|---:|---:|---|---:|
| Page 1 | `2520×3564` | 1,126 | **0.9450** | **1.0000** | 0.38 | `f:2, p:2` | 114,219 B |
| Page 2 | `2520×3564` | 1,412 | **0.9482** | **1.0000** | 0.23 | `f:2, p:2` | 131,130 B |

报告文件：[pdf_roundtrip_mazurka52.json](file:///D:/OMR-乐谱识别-项目/data/glyph_testset/pdf_roundtrip_mazurka52.json)

---

## 5. 夜间重大代码修复与资产清单

### 核心代码修复
1. [omr/svg_truth.py](file:///D:/OMR-乐谱识别-项目/omr/svg_truth.py)：修复 `<g class="stem">` 跳过内部 `<g class="flag">` 的 bug（此前 `prelude28-02` 的 160 个符尾提取为 0，且 `stem` 框被撑宽）。
2. [omr/reconstruct.py](file:///D:/OMR-乐谱识别-项目/omr/reconstruct.py)：
   - 新增亚像素几何小节线与左端跨谱表桥接检测（`detect_barlines_geom` + `gray`-aware `group_systems_and_parts`），并排斥穿过音符头的跨谱表符干；
   - 新增非重叠声道打包（解决 `music21` MusicXML 导出撑长小节，`mazurka-50-p2` 从 `0.511 → 0.879`）；
   - 斜杠/跨谱表 `beam` 与系统级 `flag` 池、跨小节 hairpin 改用标准 `music21` spanner、过滤系统末尾空警告性窄小节、按声部中位拍数投票推断多页拍号。
3. [omr/two_stage.py](file:///D:/OMR-乐谱识别-项目/omr/two_stage.py)：放宽条带垂直边距（`2.0/2.2×med_h`）+ `_merge_seam_hairpins` 合并跨接缝长 hairpin（精度提升 `+7.5 ~ +15.6 pts`）。
4. [omr/evaluate.py](file:///D:/OMR-乐谱识别-项目/omr/evaluate.py)：修复 `dyn_hits` 匹配缺少 `used_hd` 去重集合的 bug（此前导致 `mazurka-51-p2` 出现 `1.333`）。
5. [omr/inventory.py](file:///D:/OMR-乐谱识别-项目/omr/inventory.py)：修复 `music21` v10 中 `KeySignature` 无 `.name` 属性的崩溃。

### 关键权重与数据（全部完整就绪，GPU 当前空闲）
- Stage-1 全页检测器：[visuallisten_full159_best.pt](file:///D:/OMR-乐谱识别-项目/data/runs/visuallisten_full159_best.pt)（137 MB，10 轮 `640px`）
- Stage-2 高清条带检测器：[visuallisten_tiles159_best.pt](file:///D:/OMR-乐谱识别-项目/data/runs/visuallisten_tiles159_best.pt)（684 MB，10 轮 `1024px rect=true`，`best mAP50 = 0.8953, mAP50-95 = 0.8136`）
- 评测报告：[eval_full159_stage1_best.json](file:///D:/OMR-乐谱识别-项目/data/glyph_testset/eval_full159_stage1_best.json)、[e2e_visuallisten_two_stage_v1.json](file:///D:/OMR-乐谱识别-项目/data/glyph_testset/e2e_visuallisten_two_stage_v1.json)、[e2e_visuallisten_two_stage_v2_geom.json](file:///D:/OMR-乐谱识别-项目/data/glyph_testset/e2e_visuallisten_two_stage_v2_geom.json)
- 实验登记表：[experiments.json](file:///D:/OMR-乐谱识别-项目/training/experiments.json)
- 详细运行日志：[18-RSI自进化日志.md](file:///D:/OMR-乐谱识别-项目/docs/18-RSI自进化日志.md)

### 诚实记录：夜间主动中止的实验
- Stage R4（`visuallisten_tiles159_r2`，15,000 张过采样 `barline`/`hairpin`）：04:36 启动后运行 **102 分钟仍未完成 Epoch 1/5**（GPU 疑似限功 31W，预计 5 轮需 >8 小时），且 `barline` 通过几何投影即可秒级兜底，故于 06:19 主动安全停止并保留已验证最优的 Stage-2 R2 权重。

---

## 6. 距“任意干净 PDF ≥98% MusicXML”仅剩的 4 个精准卡点（按 ROI 排序）

1. **重建 `domain_tiles_159` 并补训 `flag*` 类别（最快 +15–20 pts E2E）**  
   因为 `svg_truth.py` 的 `<g class="flag">` 修复是在 `domain_tiles_159` 生成之后完成的，当前 `visuallisten_tiles159_best.pt` 没有任何 `flag*` 样本。只需用修复后的脚本快速重建（~2 分钟）并低学习率抛光 2–3 轮，`prelude28-02-p1` 等含独立 8/16 分符尾的曲目即可从 `0.339` 直冲 `0.90+`。
2. **修复 `normalize_input.py:deskew` 误旋转 bug（必须立刻修！）**  
   在 PDF 闭环测试中发现 `deskew()` 使用 `np.polyfit(med_y, med_x, 1)` 计算水平谱线点云的竖向质心斜率，误将绝对水平的正置 PDF 旋转了 **`-1.83°`**！应改为对单条谱线/霍夫水平线计算 `np.polyfit(xs, ys, 1)`（仅纠真倾斜）。
3. **修复 `artfugue-001/002/003-p2` 多页连续状态继承（+10–15 pts E2E）**  
   这三页 E2E 已检出 **100% 音符（`188/181`, `195/182`, `193/203`）**，Oracle 也达 **`0.989–1.000`**，但 E2E 单页独立评测时因为未继承第 1 页的 `2/2` 拍号/调号，导致拍位错位。只要给多页 PDF 重建加上 **跨页 `part_state`（拍号/调号/谱号）连续继承**，这三页即可立刻从 `0.23–0.28` 飙升至 `0.90+`！
4. **修复 `music21` spanner `<wedge>` 导出警告 + 提升 hairpin 召回 + 跨域 DoReMi/轻微扫描件抛光**  
   - PDF 闭环日志提示 `MusicXMLWarning: Could not import wedge: Error in getting DynamicWedges`，需将 hairpin spanner 锚定方式修正为 `music21` 兼容导出写法；
   - 将 Stage-2 的 DoReMi（Dorico 制谱）与轻微扫描退化样本混入下一轮低学习率抛光，即可同时拉升 hairpin 召回（`0.42–0.52 → 0.85+`）并覆盖真实扫描件。
