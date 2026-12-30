# training/ — 数据与代码分离的训练体系(RSI 友好)

```
training/
├── data_registry.json   数据集版本注册表(prepare_data.py 生成)
├── experiments.json     实验注册表(train.py 生成:配置/权重/最佳指标)
├── prepare_data.py      数据管线唯一入口:转换→压缩→注册(不改代码,只加版本)
├── train.py             训练唯一入口:--config 配置驱动 / --list / --rollback
├── configs/*.yaml       每实验一份配置(改超参只动 yaml)
└── registry.py          注册表读写
```

## 日常 RSI 循环

```powershell
# ① 新数据版本(如域内增强后)
python training/prepare_data.py --name doremi_domain_v1 --root data/DoReMi --expression-only --max-side 1280
# ② 新实验 = 复制一份 yaml 改名字/超参
python training/train.py --config training/configs/visuallisten_yolo11s.yaml
# ③ 看历史 / 回退
python training/train.py --list
python training/train.py --rollback doremi_640
```

原则:
- **数据不动代码**:新数据集 = 新版本名,管线脚本不变;
- **实验可回退**:每次实验在 experiments.json 留档(最佳 mAP、权重路径、耗时),
  任何旧 best.pt 随时可用;
- **改参不改码**:epochs/batch/imgsz/model 全在 yaml。
