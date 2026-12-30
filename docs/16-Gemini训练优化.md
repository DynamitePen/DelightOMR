# 16 · Gemini(gemini-4-helium)训练方案优化建议(2026-12-29)

> 用 Gemini 评审"159 保头微调过拟合"问题,得到的高质量诊断与修改清单。

## 诊断:为什么 epoch 3 见顶后崩

1. **warmup_epochs=3.0(默认)**:前 3 轮 lr 爬坡,epoch3 是有效 lr 很小的时刻;
   一过 3 进入满额 lr0,权重开始冲坏预训练特征 → 解释 F1 在 epoch3 见顶。
2. **fliplr=0.5(默认开)**:水平翻转把 p→q、f/s/z/r 变镜像乱码(字母语义错误)。
3. **mosaic=1.0**:整页乐谱开 mosaic,破坏小力度字母与版面结构。
4. **153 空类被当背景(target=0)持续压制**:训练越久,预训练符号特征漂移越严重→召回崩。
5. **nbs=64 → batch=8 实际 accumulate=8**:每轮仅 ~11 次优化器更新(893页)。

## 修改清单(关键项)

| 参数 | 值 | 原因 |
|---|---|---|
| optimizer | AdamW | 显式 |
| lr0 | 1e-4 | 冻结 backbone 的微调 lr |
| lrf / cos_lr | 0.05 / True | 平滑衰减锁峰值 |
| warmup_epochs | 1.0 | 缩短热身 |
| weight_decay | 0.01 | 抑过拟合 |
| freeze | 10 | 冻 backbone(0..9) |
| epochs / patience | 12 / 4 | 峰值在前段 |
| **save_period** | **1** | **每轮存权重,用位置F1挑最优(防丢峰值)** |
| fliplr / flipud | 0 / 0 | 字母禁翻转 |
| mosaic / mixup / copy_paste / erasing | 0 | 禁破坏小目标 |
| scale / translate | 0.2 / 0.05 | 限幅度 |
| hsv_h/s/v | 0/0/0.15 | 乐谱近灰度 |
| nbs | 16 | accumulate=2,每轮~45次更新 |
| cache | ram | 893张640图~1.1GB,提速 |
| workers | 2(Windows报错改0) | |
| amp | True | 8GB开FP16 |

## 完整代码(可直接用)

```python
model = YOLO("YOLOv8x_Symbols.pt")
model.train(data="dynamics_159.yaml", imgsz=640, batch=8, nbs=16,
    epochs=12, patience=4, save_period=1, optimizer="AdamW", lr0=1e-4,
    lrf=0.05, cos_lr=True, warmup_epochs=1.0, weight_decay=0.01, freeze=10,
    fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0,
    erasing=0.0, degrees=0.0, scale=0.2, translate=0.05,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.15, cache="ram", workers=2, amp=True,
    seed=42, name="ep12_frz10_lr1e4")
```
