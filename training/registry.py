"""training/registry — 数据集与实验注册表(JSON,人可读,支持回退与对比)。

data_registry.json:    数据集版本 → 生成参数/路径/类别数
experiments.json:      训练实验 → 配置/权重路径/最佳指标
"""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_REGISTRY = ROOT / "data_registry.json"
EXPERIMENTS = ROOT / "experiments.json"


def load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def register_dataset(name: str, path: str, meta: dict):
    reg = load(DATA_REGISTRY)
    reg[name] = {"path": str(path), "registered": datetime.now().isoformat(timespec="seconds"),
                 **meta}
    save(DATA_REGISTRY, reg)
    return reg


def get_dataset(name: str):
    return load(DATA_REGISTRY).get(name)


def register_experiment(name: str, meta: dict):
    reg = load(EXPERIMENTS)
    reg[name] = {"registered": datetime.now().isoformat(timespec="seconds"), **meta}
    save(EXPERIMENTS, reg)
    return reg


def list_experiments():
    reg = load(EXPERIMENTS)
    rows = []
    for name, m in reg.items():
        rows.append((name, m.get("best_map50"), m.get("weights"), m.get("data_version")))
    rows.sort(key=lambda x: (x[1] is None, -(x[1] or 0)))
    return rows


def best_weights(data_version: str | None = None):
    """按数据版本找历史最佳权重(回退用)。"""
    reg = load(EXPERIMENTS)
    cands = [(n, m) for n, m in reg.items()
             if data_version is None or m.get("data_version") == data_version]
    cands.sort(key=lambda x: -(x[1].get("best_map50") or 0))
    return cands[0] if cands else None
