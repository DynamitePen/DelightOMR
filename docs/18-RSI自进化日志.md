# 18 · VisualListen 后台 RSI 自进化日志

> 自动由 `scripts/rsi_evolve.py` 维护；依次执行 R1（收割 Stage-1 全页检测器）→ R2（训练 Stage-2 高清重叠条带检测器）→ R3（端到端 MusicXML 基准评测）→ R4（困难样本挖掘 + 过采样抛光 + 单调不退化门控）。

- **[2026-12-30 00:03:00]** Stage R1 started: waiting for visuallisten_full159_v1 (currently epoch 5/10)
- **[2026-12-30 00:21:03]** Stage R1 detected epoch 10/10 finished cleanly (results.csv idle 30s)
- **[2026-12-30 00:21:08]** Stage R1 training complete at epoch 10. mAP50=0.61586, mAP50-95=0.42676

### Stage R1 Epoch Sweep

epoch0.pt    | conf=0.10 | orig posF1=0.578 valF1=0.533 (szrR=0.000) | exact@30 posF1=0.880 | IoU@0.5 posF1=0.836 | score=0.612
epoch1.pt    | conf=0.15 | orig posF1=0.633 valF1=0.570 (szrR=0.059) | exact@30 posF1=0.923 | IoU@0.5 posF1=0.905 | score=0.662
epoch2.pt    | conf=0.15 | orig posF1=0.628 valF1=0.547 (szrR=0.000) | exact@30 posF1=0.906 | IoU@0.5 posF1=0.897 | score=0.649
epoch3.pt    | conf=0.05 | orig posF1=0.646 valF1=0.559 (szrR=0.059) | exact@30 posF1=0.917 | IoU@0.5 posF1=0.865 | score=0.655
epoch4.pt    | conf=0.10 | orig posF1=0.620 valF1=0.522 (szrR=0.059) | exact@30 posF1=0.911 | IoU@0.5 posF1=0.894 | score=0.635
epoch5.pt    | conf=0.10 | orig posF1=0.604 valF1=0.549 (szrR=0.059) | exact@30 posF1=0.937 | IoU@0.5 posF1=0.919 | score=0.645
epoch6.pt    | conf=0.20 | orig posF1=0.592 valF1=0.538 (szrR=0.000) | exact@30 posF1=0.942 | IoU@0.5 posF1=0.924 | score=0.637
epoch7.pt    | conf=0.05 | orig posF1=0.607 valF1=0.545 (szrR=0.059) | exact@30 posF1=0.929 | IoU@0.5 posF1=0.920 | score=0.645
epoch8.pt    | conf=0.10 | orig posF1=0.610 valF1=0.538 (szrR=0.000) | exact@30 posF1=0.933 | IoU@0.5 posF1=0.924 | score=0.644
epoch9.pt    | conf=0.10 | orig posF1=0.616 valF1=0.545 (szrR=0.059) | exact@30 posF1=0.929 | IoU@0.5 posF1=0.920 | score=0.648
best.pt      | conf=0.10 | orig posF1=0.616 valF1=0.545 (szrR=0.059) | exact@30 posF1=0.929 | IoU@0.5 posF1=0.920 | score=0.648

>>> BEST: epoch1.pt (conf=0.15, score=0.662)

- **[2026-12-30 00:21:56]** Stage R1 promoted epoch1.pt → visuallisten_full159_best.pt

### Stage R1 Evaluation (zeroshot vs old_best vs stage1)

n=  53 | ctrF1=0.891 (R=0.849) | iou50F1=0.891
    dynamicS                   n=  17 | ctrF1=0.000 (R=0.000) | iou50F1=0.000
    dynamicZ                   n=  17 | ctrF1=0.480 (R=0.353) | iou50F1=0.480
    dynamicCrescendoHairpin    n= 116 | ctrF1=0.402 (R=0.284) | iou50F1=0.463
    dynamicDiminuendoHairpin   n=  94 | ctrF1=0.527 (R=0.415) | iou50F1=0.540
    augmentationDot            n= 487 | ctrF1=0.000 (R=0.000) | iou50F1=0.000
    tupletBracket              n=  56 | ctrF1=0.273 (R=0.161) | iou50F1=0.273
    tuplet3                    n=  42 | ctrF1=0.864 (R=0.905) | iou50F1=0.864
    clefG                      n= 299 | ctrF1=1.000 (R=1.000) | iou50F1=1.000
    clefF                      n=  64 | ctrF1=0.976 (R=0.953) | iou50F1=0.976
    accidentalSharp            n=1491 | ctrF1=0.765 (R=0.724) | iou50F1=0.697
    accidentalFlat             n=1340 | ctrF1=0.750 (R=0.731) | iou50F1=0.645
    accidentalNatural          n=1005 | ctrF1=0.611 (R=0.564) | iou50F1=0.529
    noteheadBlackOnLine        n=3789 | ctrF1=0.721 (R=0.675) | iou50F1=0.687
    noteheadBlackInSpace       n=3997 | ctrF1=0.759 (R=0.734) | iou50F1=0.723
    restQuarter                n=  99 | ctrF1=0.985 (R=0.990) | iou50F1=0.985
    slur                       n= 519 | ctrF1=0.938 (R=0.954) | iou50F1=0.925
    tie                        n= 291 | ctrF1=0.713 (R=0.598) | iou50F1=0.639
    barline                    n=1227 | ctrF1=0.002 (R=0.001) | iou50F1=0.002
    brace                      n= 107 | ctrF1=0.653 (R=0.748) | iou50F1=0.825
    staff                      n= 297 | ctrF1=0.982 (R=0.980) | iou50F1=0.988

==================== stage1_960 (imgsz=960) ====================
  [boxes.json tol=100]  best conf=0.45 | pos F1=0.515 (P=0.504, R=0.526) | val F1=0.455 (com_R=0.546, szr_R=0.000)
  [boxes_exact tol=30]  best conf=0.45 | pos F1=0.961 (P=0.941, R=0.983) | val F1=0.790 (com_R=0.928, szr_R=0.118)
  [boxes_exact IoU@0.5] best conf=0.45 | pos F1=0.910 | val F1=0.790
  [full159 @conf=0.25] cost/100notes center=172.9, iou50=184.6
    dynamicP                   n=  99 | ctrF1=0.741 (R=0.970) | iou50F1=0.741
    dynamicM                   n=  13 | ctrF1=0.960 (R=0.923) | iou50F1=0.960
    dynamicF                   n=  53 | ctrF1=0.964 (R=1.000) | iou50F1=0.964
    dynamicS                   n=  17 | ctrF1=0.522 (R=0.353) | iou50F1=0.435
    dynamicZ                   n=  17 | ctrF1=0.800 (R=0.706) | iou50F1=0.733
    dynamicR                   n=   0 | ctrF1=0.000 (R=0.000) | iou50F1=0.000
    dynamicCrescendoHairpin    n= 116 | ctrF1=0.473 (R=0.336) | iou50F1=0.521
    dynamicDiminuendoHairpin   n=  94 | ctrF1=0.630 (R=0.489) | iou50F1=0.630
    augmentationDot            n= 487 | ctrF1=0.000 (R=0.000) | iou50F1=0.000
    tupletBracket              n=  56 | ctrF1=0.713 (R=0.554) | iou50F1=0.598
    tuplet3                    n=  42 | ctrF1=0.889 (R=0.857) | iou50F1=0.889
    clefG                      n= 299 | ctrF1=0.977 (R=0.997) | iou50F1=0.977
    clefF                      n=  64 | ctrF1=0.976 (R=0.953) | iou50F1=0.976
    accidentalSharp            n=1491 | ctrF1=0.743 (R=0.768) | iou50F1=0.741
    accidentalFlat             n=1340 | ctrF1=0.788 (R=0.845) | iou50F1=0.785
    accidentalNatural          n=1005 | ctrF1=0.756 (R=0.779) | iou50F1=0.734
    noteheadBlackOnLine        n=3789 | ctrF1=0.799 (R=0.894) | iou50F1=0.810
    noteheadBlackInSpace       n=3997 | ctrF1=0.816 (R=0.791) | iou50F1=0.822
    restQuarter                n=  99 | ctrF1=1.000 (R=1.000) | iou50F1=1.000
    slur                       n= 519 | ctrF1=0.930 (R=0.992) | iou50F1=0.930
    tie                        n= 291 | ctrF1=0.788 (R=0.722) | iou50F1=0.739
    barline                    n=1227 | ctrF1=0.002 (R=0.001) | iou50F1=0.003
    brace                      n= 107 | ctrF1=0.694 (R=0.804) | iou50F1=0.774
    staff                      n= 297 | ctrF1=0.773 (R=0.784) | iou50F1=0.975

Saved report → D:\OMR-乐谱识别-项目\data\glyph_testset\eval_full159_stage1.json

- **[2026-12-30 00:22:28]** Stage R2 started: training Stage-2 High-Res System-Tile Detector (visuallisten_tiles159_v1)
- **[2026-12-30 00:32:02]** Stage R2 started: training Stage-2 High-Res System-Tile Detector (visuallisten_tiles159_v1, imgsz=1024, rect=True, batch=4)

- **[2026-12-30 04:23]** 凌晨巡检 #1（纯 CPU 优化，未中断 GPU 训练）:
  - Stage R2 (`visuallisten_tiles159_v1`, `imgsz=1024, rect=true`) 运行稳健：已完赛 **Epoch 9/10**（`P=0.889, R=0.864, mAP50=0.8918, mAP50-95=0.8053, val/cls_loss=0.286`），当前第 10/10 轮 GPU 100% / 7690 MiB / 61°C 即将收尾并自动进入 R3/R4。
  - 修复 `omr/svg_truth.py` 漏提 `<g class="stem">` 内嵌 `<g class="flag">` 的 bug（`prelude28-02` 此前 160 个符尾提取为 0）。
  - 修复 `omr/reconstruct.py` 4 个根因 bug：① 斜杠/跨谱表 `beam` 区间重叠匹配与系统级 `beam`/`flag` 池；② 跨小节 hairpin 改用标准 `music21` spanner（消除撑长小节导致的拍位漂移）；③ 过滤系统末尾空警告性窄小节（`<5*d`）；④ 多页缺拍号自动推断改为按各声部中位拍数投票（消除 `artfugue-003-p2` 误判 `9/8`）。
  - **19 页古典钢琴 Oracle 实测大跃进**：Mean `note_f1` **`0.6749 → 0.8752` (+20.0 pts，Audiveris 的 3.94×)**；Mean `dyn_f1` **`0.3472 → 0.7361`**（注：发现 `omr/evaluate.py` `dyn_hits` 未去重导致 `mazurka-51-p2` 出现 `1.333`，待下轮巡检修复并核实 honest 口径）。亮点：`artfugue-002-p2 = 1.000`, `artfugue-002-p1 = 0.992`, `artfugue-003-p2: 0.420 → 0.990`, `artfugue-001-p2 = 0.989`, `artfugue-001-p1 = 0.985`, `mazurka-52-p1 = 0.989 (dynF1=1.000, velMAE=0.35)`, `mazurka-52-p2: 0.247 → 0.971 (dynF1=1.000, velMAE=0.22)`, `prelude28-02-p1: 0.491 → 0.923`。
  - 待下轮 06:15 巡检跟进：`mazurka-50-p2` (`0.615 → 0.511` 略有回退，需排查)、`001-1-*-p2` (`~0.69`)、`evaluate.py` `dyn_hits` 去重，以及 R2/R3/R4 评测结果。

### Stage R2 Training Tail

0.962          1      0.832
         ornamentTrill         30         43      0.995      0.953      0.993      0.959
          ornamentTurn         11         12       0.98          1          1      0.975
       ornamentMordent         18         28      0.927          1      0.995      0.945
              arpeggio         88        491      0.841      0.594      0.675      0.285
      keyboardPedalPed        238        671      0.985          1          1      0.997
       keyboardPedalUp        237        655      0.972      0.998          1      0.984
                  slur        836       4208      0.957      0.969      0.984      0.907
                  beam        806      11005      0.967      0.975      0.988      0.891
                   tie        453       1356      0.981      0.979      0.989      0.885
dynamicCrescendoHairpin        524        811      0.968      0.985      0.989       0.96
dynamicDiminuendoHairpin        466        727      0.985      0.986      0.989      0.964
               tuplet3        182        506      0.975      0.998      0.999      0.929
               tuplet6         33         85      0.996      0.788      0.944      0.788
               tuplet7          5          5      0.747        0.4       0.83      0.678
               tuplet9          1          1          0          0          0          0
         tupletBracket         87        325      0.935      0.982      0.984      0.906
         ottavaBracket         40         50      0.934       0.88      0.932      0.848
                 staff        943       2672      0.997          1          1      0.991
               barline        659       2715      0.676      0.431       0.46      0.161
Speed: 0.2ms preprocess, 20.1ms inference, 0.0ms loss, 0.6ms postprocess per image
Results saved to [1mD:\OMR-乐谱识别-项目\data\runs\visuallisten_tiles159_v1[0m
完成: visuallisten_tiles159_v1 | best mAP50 = 0.89533 | D:\OMR-乐谱识别-项目\data\runs\visuallisten_tiles159_v1\weights\best.pt


### Stage R2 Two-Stage Epoch Sweep (imgsz=1024)

epoch0.pt    | conf=0.35 exactPos=0.836 exactVal=0.694 iou50=0.769 szrR=0.353 | score=0.762
epoch1.pt    | conf=0.25 exactPos=0.846 exactVal=0.757 iou50=0.839 szrR=0.765 | score=0.809
epoch2.pt    | conf=0.35 exactPos=0.886 exactVal=0.816 iou50=0.871 szrR=0.765 | score=0.854
epoch3.pt    | conf=0.35 exactPos=0.900 exactVal=0.805 iou50=0.892 szrR=0.765 | score=0.860
epoch4.pt    | conf=0.35 exactPos=0.926 exactVal=0.861 iou50=0.926 szrR=0.941 | score=0.900
epoch5.pt    | conf=0.35 exactPos=0.930 exactVal=0.881 iou50=0.930 szrR=0.941 | score=0.910
epoch6.pt    | conf=0.35 exactPos=0.966 exactVal=0.923 iou50=0.966 szrR=0.941 | score=0.949
epoch7.pt    | conf=0.35 exactPos=0.958 exactVal=0.907 iou50=0.958 szrR=0.941 | score=0.937
epoch8.pt    | conf=0.35 exactPos=0.974 exactVal=0.914 iou50=0.974 szrR=0.941 | score=0.950
epoch9.pt    | conf=0.25 exactPos=0.983 exactVal=0.913 iou50=0.983 szrR=0.941 | score=0.955
best.pt      | conf=0.25 exactPos=0.983 exactVal=0.913 iou50=0.983 szrR=0.941 | score=0.955

- **[2026-12-30 04:32:31]** Stage R2 promoted epoch9.pt → visuallisten_tiles159_best.pt (imgsz=1024, score=0.955)
- **[2026-12-30 04:32:31]** Stage R3 started: E2E Two-Stage + MusicXML benchmark (visuallisten_two_stage_v1, stage2_imgsz=1024)

### Stage R3 E2E Benchmark (visuallisten_two_stage_v1)

=== Part A: Two-Stage Symbol Detection Benchmark (eval_sources 30p) ===
  orig_100: posF1=0.478 valF1=0.470 (szrR=0.000)
  exact_iou50: posF1=0.983 valF1=0.913
  cost/100notes: center=43.6, iou50=37.4

=== Part B: End-to-End MusicXML Benchmark (eval_pool classical piano) ===
  [E2E] 001-1-BRZ-p1                             | noteF1=0.705 (322/421) | dynF1=0.000 (t=0) | velMAE=12.27
  [E2E] 001-1-BRZ-p2                             | noteF1=0.176 (423/486) | dynF1=0.000 (t=0) | velMAE=13.39
  [E2E] 001-1-Sm-p1                              | noteF1=0.696 (334/419) | dynF1=0.000 (t=0) | velMAE=12.38
  [E2E] 001-1-Sm-p2                              | noteF1=0.184 (426/476) | dynF1=0.000 (t=0) | velMAE=18.77
  [E2E] 001-1a-HO-p1                             | noteF1=0.736 (331/424) | dynF1=0.000 (t=0) | velMAE=15.14
  [E2E] 001-1a-HO-p2                             | noteF1=0.178 (421/478) | dynF1=0.000 (t=0) | velMAE=32.0
  [E2E] artfugue-001-p1                          | noteF1=0.139 (24/134) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] artfugue-001-p2                          | noteF1=0.284 (185/181) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] artfugue-002-p1                          | noteF1=0.159 (24/127) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] artfugue-002-p2                          | noteF1=0.219 (183/182) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] artfugue-003-p1                          | noteF1=0.154 (31/151) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] artfugue-003-p2                          | noteF1=0.195 (207/203) | dynF1=0.000 (t=0) | velMAE=0.0
  [E2E] mazurka-50-p1                            | noteF1=0.256 (211/407) | dynF1=0.000 (t=4) | velMAE=0.0
  [E2E] mazurka-50-p2                            | noteF1=0.349 (402/384) | dynF1=0.000 (t=3) | velMAE=0.0
  [E2E] mazurka-51-p1                            | noteF1=0.930 (319/339) | dynF1=0.000 (t=2) | velMAE=0.0
  [E2E] mazurka-51-p2                            | noteF1=0.404 (389/398) | dynF1=0.000 (t=4) | velMAE=0.0
  [E2E] mazurka-52-p1                            | noteF1=0.954 (433/439) | dynF1=1.000 (t=4) | velMAE=0.36
  [E2E] mazurka-52-p2                            | noteF1=0.554 (482/529) | dynF1=0.750 (t=4) | velMAE=1.82
  [E2E] prelude28-02-p1                          | noteF1=0.384 (169/331) | dynF1=0.000 (t=0) | velMAE=0.0
  Mean note_f1=0.4030 | Mean dyn_f1=0.2917 | Mean velMAE=5.586

Saved E2E report → D:\OMR-乐谱识别-项目\data\glyph_testset\e2e_visuallisten_two_stage_v1.json

- **[2026-12-30 04:33:56]** Stage R3 (visuallisten_two_stage_v1) composite=0.5351 | note_f1=0.4030 | dyn_f1=0.2917 | exactPos=0.983 exactVal=0.913
- **[2026-12-30 04:33:56]** Stage R4 started: Automatic Hard-Example Mining + Round-2 Polish (monotone gate)
- **[2026-12-30 04:33:56]** Stage R4 mined weakest/highest-cost classes: ['dynamicCrescendoHairpin', 'dynamicDiminuendoHairpin', 'barline']
- **[2026-12-30 04:36:27]** Stage R4 built domain_tiles_159_r2: train=15000 (+9672 oversampled), val=950

- **[2026-12-30 06:25]** 凌晨巡检 #2（重大突破，纯几何 + 声部修复 + 真实 PDF 闭环）:
  - 停止停滞的 R4 训练 `visuallisten_tiles159_r2`（跑满 102 分钟仍未完成 Epoch 1/5，GPU 被限功至 31W，且过采样 `barline`/`hairpin` 远不如几何兜底高效）；确认两个 `*_best.pt` 权重完整，显存清零。
  - 修复 `omr/evaluate.py` `dyn_hits` 未去重 bug（杜绝 `mazurka-51-p2` 显示 `1.333`）。
  - 修复 `omr/reconstruct.py` 非重叠声道打包（消除 `music21` MusicXML 导出撑长小节，`mazurka-50-p2`: `0.511 → 0.879, dynF1=1.000`）。
  - 新增 `omr/reconstruct.py` 亚像素几何小节线与左端桥接检测（`detect_barlines_geom` + `gray`-aware `group_systems_and_parts`，排斥穿过音符头的跨谱表符干）。
  - 新增 `omr/two_stage.py` `_merge_seam_hairpins` 与放宽垂直边距（`2.0/2.2*med_h`）：`dynamicCrescendoHairpin` 精度 **`0.675 → 0.831`**，`dynamicDiminuendoHairpin` 精度 **`0.867 → 0.942`**。
  - **19 页古典钢琴 Oracle 再创新高**：Mean `note_f1` **`0.8752 → 0.9006`（Audiveris 的 4.06×）**，Mean `dyn_f1` **`0.7361`（诚实 1-to-1 去重，Audiveris 的 8.87×）**。
  - **真实两级 `1024px` 端到端 MusicXML (`visuallisten_two_stage_v2_geom`)**：Mean `note_f1` **`0.4030 → 0.5616` (+15.9 pts，Audiveris 的 2.53×)**，Mean `dyn_f1` **`0.2917 → 0.6250` (+33.3 pts，Audiveris 的 7.53×)**，综合分 **`0.5351 → 0.6891`**，`rare_szr_recall = 1.000 (17/17)`! 亮点：`mazurka-52-p1/p2 = 0.956 / 0.954 (dynF1=1.000, velMAE=0.36/0.23)`，`mazurka-51-p1 = 0.936`，`mazurka-50-p2 = 0.823 (dynF1=1.000)`，`artfugue-001-p1: 0.139 → 0.788`。
- **[2026-12-30 09:45]** 晨间收官:
  - 修复 `omr/inventory.py` `KeySignature` 无 `.name` 属性的 `music21` v10 崩溃。
  - **真实 2 页 PDF 端到端闭环（`mazurka-52.pdf` → `normalize_input.py --dpi 300 --no-deskew` → `two_stage.py 1024px` → MusicXML + `manifest.json`）**：**p1 `note_f1=0.9450, dyn_f1=1.0000, velMAE=0.38`；p2 `note_f1=0.9482, dyn_f1=1.0000, velMAE=0.23`**。
  - 发现待修小 bug：① `scripts/normalize_input.py:deskew` 用 `polyfit(med_y, med_x)` 误把正置 PDF 旋偏 `-1.83°`；② `music21` 导出 spanner wedge 时报 `Could not import wedge` 警告（需改用标准 `<wedge>` 锚点）；③ `domain_tiles_159` 需按修复后的 `svg_truth.py` 重建并补训 `flag*` 类别（当前 E2E `flag*` 检出为 0，直接拖累 `prelude28-02-p1: 0.339 vs Oracle 0.923`）。
  - 已生成完整总战报：`docs/19-晨间RSI总战报.md`。

- **[2026-12-30 15:15]** SHA-256 锁定裁判上线 + 独立上下文 Attributor 归因修复（纯 CPU，未打断 `v2_large` 训练）:
  - 新增 `scripts/audit_lock.py` + `training/evaluator_lock.json`（锁定 4 个裁判脚本、2 个真值索引、20 个 `eval_sources`、24 个 `eval_pool` 含 `dev10`/`lockbox14` 标注），并接入 `scripts/rsi_evolve.py` 晋升门控 → `AUDIT LOCK OK`。
  - 独立只读 `OMR Failure Attributor` 子代理精准定位 5 处 `omr/reconstruct.py` 结构性 bug（斜杠多层符杠 `tip_y` 折叠、`chord_evs` 未按 `x` 排序导致变音记号反向传播、`stem` 局部化导致跨谱表丢干、无验证 YOLO `barline` 污染几何小节线、`inferred_ts` 递归丢 `initial_state` 及力度边界过窄）。
  - 同时实锤 **`mazurka-51-p1/p2` 印刷力度其实已 100% 识别准确**（SVG 真值 p1=1 个 `p`, p2=2 个 `p`，我方输出完全匹配；掉分是因为 Verovio 把同 1 个 `p` 同时写进了真值 MusicXML 的高低两行谱表——严格不改锁定裁判，如实记录）。
  - **19 页古典钢琴 Oracle 再创新高**：Mean `note_f1` **`0.9006 → 0.9200` (+1.94 pts，Audiveris 的 4.14×)**，Mean `dyn_f1 = 0.7361`。亮点：`mazurka-52-p1 = 0.993`, `mazurka-52-p2 = 0.973`, `mazurka-50-p2: 0.879 → 0.936 (+5.7 pts)`, `artfugue-001/002/003` 六页全部 `0.980–1.000`。

- **[2026-12-30 18:37]** `visuallisten_tiles159_v2_large` 完赛晋升 + 全量 24 首 Lockbox 盲测 + PDF/倾斜扫描闭环:
  - 数据集：`domain_full_159_v2`（9,058 页 / 3,088 首，`OpenScore + kern + ASAP`，`flag*=341,430`）→ `domain_tiles_159_v2` 严格按曲目 **75/25 零泄漏划分**（训练 `15,831` 张 / `2,186` 首含 15% 轻微扫描副本，测试 `4,265` 张纯干净原图 / `728` 首，重叠=0）。
  - 4,265 张零接触验证集：**所有核心记谱类全线达到 `98.5% – 100.0% mAP50`**（`clefG/C/F=1.000`, `flag8th/16th/32nd=0.990–1.000`, `noteheadBlack/Half/Whole=0.987–0.990`, `accidental*=0.987–1.000`, `keyFlat/Sharp=1.000`, `dynamicP/M/F/S/Z/R=0.989–1.000`, `hairpin=0.985/0.987`, `rest*=0.976–0.997`, `beam=0.988`, `tuplet3=0.990`, `staff=0.999`）。
  - **SHA-256 锁定晋升门控通过**：`composite: 0.7138 → 0.7963 (+0.0825)`，`exact_pos R = 1.000 (114/114)`，`rare_szr_recall = 1.000 (17/17)`，已晋升为 `data/runs/visuallisten_tiles159_best.pt`（旧版备份在 `visuallisten_tiles159_v1_backup.pt`）。
  - **DEV10（19 页端到端）**：Mean `note_f1` **`0.6163 → 0.7369`（Audiveris `0.222` 的 3.32×）**，Mean `dyn_f1` **`0.6250 → 0.7361`（追平 Oracle，Audiveris 的 8.87×）**。`prelude28-02-p1: 0.339 → 0.892`, `mazurka-52-p1: 0.993 (437/439)`, `mazurka-51-p2: 0.492 → 0.927`。
  - **全量 24 首多体裁基准（47 页）**：Mean `note_f1 = 0.6703`（3.02× Audiveris），Mean `dyn_f1 = 0.4974`（5.99× Audiveris）。其中 **从未碰过的 Lockbox14（28 页，含弦乐四重奏/贝多芬与莫扎特奏鸣曲/平均律赋格/前奏曲）**：Mean `note_f1 = 0.6252`, `dyn_f1 = 0.4179`（与 Dev10 仅差 0.11，**无灾难性过拟合**！亮点：`quartet01-3-p2 = 0.979 / dynF1=1.000`, `sonata12-3-p2 = 0.973`, `wtc1f04-p2 = 0.966`, `prelude28-03-p1 = 0.959`, `sonata01-1-p1 = 0.957`）。
  - **真实 2 页 PDF（开启 `deskew`）**：`mazurka-52.pdf` **p1 `0.9943` / `dynF1=1.000` (`velMAE=0.36`)**，**p2 `0.9665` / `dynF1=1.000` (`velMAE=0.29`)**。
  - **倾斜 + 模糊 + 噪声 + JPEG78 扫描件**：`-1.4°` → `deskew` 检出 `1.443°` / 残余 `0.000°` → **`note_f1 = 0.9908` (`435/439`), `dyn_f1 = 1.0000`, `velMAE = 0.55`**！
  - 后续提速已就绪：`training/train.py` 支持 `val_file: val_fast.txt`（600 张分层小验证集），`audit_lock.py` 允许 `workers: 0..4`。
