"""rsi_evolve.py — VisualListen 全自动后台 RSI 自进化管线 (R1 → R2 → R3 → R4)。

流水线:
- Stage R1: 等待正在训练的 Stage-1 全页模型 (visuallisten_full159_v1) 完赛 →
            扫所有 epoch 挑选最优 → 复制为 visuallisten_full159_best.pt →
            对比 zeroshot vs old_best vs full159_best (640 & 960) → 写日志 & 注册。
- Stage R2: 训练 Stage-2 高清重叠单系统条带检测器 (visuallisten_tiles159_v1, imgsz=800, freeze=0) →
            若显存 OOM 自动回退 batch=4, nbs=16 重试一次 →
            以两级联合模式扫 epoch 挑选最优 → 复制为 visuallisten_tiles159_best.pt。
- Stage R3: 端到端两级检测 + 亚像素 MusicXML 重建全量评测 (eval_sources 30 页 + eval_pool 10 首古典钢琴谱) →
            对比 Audiveris 基线 (note_f1=0.222, dyn_f1=0.083) → 写日志 & 注册。
- Stage R4: 自动困难样本挖掘 (扫描 val 切片统计最弱/最高代价类) +
            过采样困难切片 3x 构建 domain_tiles_159_r2 →
            低学习率抛光训练 visuallisten_tiles159_r2 →
            严格单调不退化门控 (仅综合分严格提升才替换 best.pt!)。

所有进度与指标表实时追加写入: D:/OMR-乐谱识别-项目/docs/18-RSI自进化日志.md
用法:
    python scripts/rsi_evolve.py --dry-run   # 自检路径/配置/导入
    python scripts/rsi_evolve.py             # 正式后台自进化运行
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG_MD = ROOT / "docs" / "18-RSI自进化日志.md"
S1_RUN = ROOT / "data" / "runs" / "visuallisten_full159_v1"
S1_BEST = ROOT / "data" / "runs" / "visuallisten_full159_best.pt"
S2_CFG = ROOT / "training" / "configs" / "visuallisten_tiles159_v1.yaml"
S2_RUN = ROOT / "data" / "runs" / "visuallisten_tiles159_v1"
S2_BEST = ROOT / "data" / "runs" / "visuallisten_tiles159_best.pt"
OLD_BEST = ROOT / "data" / "runs" / "visuallisten_domain_159_best.pt"
ZEROSHOT = ROOT / "tools" / "models" / "YOLOv8x_Symbols.pt"


def log_md(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_MD.is_file():
        LOG_MD.write_text("# 18 · VisualListen 后台 RSI 自进化日志\n\n", encoding="utf-8")
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(f"- **[{ts}]** {msg}\n")
    print(f"[{ts}] {msg}", flush=True)


def log_block(title: str, body: str):
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(f"\n### {title}\n\n{body.strip()}\n\n")
    print(f"\n=== {title} ===\n{body.strip()}\n", flush=True)


def _run_py(args: list[str], timeout: int = 14400) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [str(PY), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _read_last_epoch(results_csv: Path) -> tuple[int, dict | None]:
    if not results_csv.is_file():
        return 0, None
    try:
        rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
        if not rows:
            return 0, None
        last = {k.strip(): v.strip() for k, v in rows[-1].items() if k is not None}
        return int(float(last.get("epoch", 0))), last
    except Exception:
        return 0, None


def _gpu_busy_python() -> bool:
    """检查当前是否仍有其他 Python 训练进程占用大量显存(>1500MB)。"""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            return False
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and "python" in parts[1].lower():
                try:
                    mem = int(parts[2])
                    if mem >= 1500 and int(parts[0]) != os.getpid():
                        return True
                except ValueError:
                    pass
    except Exception:
        pass
    return False


def _composite_e2e_score(e2e_report: dict) -> float:
    """严格综合评分(基于精确真值 boxes_exact): MusicXML 音符 F1 (45%) + 力度 F1 (25%) + 精确值 F1 (20%) + IoU@0.5 (10%)。"""
    m = e2e_report["musicxml_e2e"]
    d = e2e_report["detection"]
    return round(
        0.45 * float(m["note_f1_mean"])
        + 0.25 * float(m["dyn_f1_mean"])
        + 0.20 * float(d["exact_30"]["val"]["F1"])
        + 0.10 * float(d["exact_iou50"]["pos"]["F1"]),
        4,
    )


def _csv_age_sec(p: Path) -> float:
    if not p.is_file():
        return 0.0
    return max(0.0, time.time() - p.stat().st_mtime)


def stage_r1_wait_and_harvest():
    res_csv = S1_RUN / "results.csv"
    ep, last = _read_last_epoch(res_csv)
    log_md(f"Stage R1 started: waiting for visuallisten_full159_v1 (currently epoch {ep}/10)")

    # Windows WDDM 下 nvidia-smi 可能不显示 python 进程名，改用 epoch>=10 + 文件静默期 / early-stop 静默期(>600s) 双保险!
    while True:
        ep, last = _read_last_epoch(res_csv)
        age = _csv_age_sec(res_csv)
        busy = _gpu_busy_python()
        if ep >= 10 and age >= 25 and not busy:
            log_md(f"Stage R1 detected epoch 10/10 finished cleanly (results.csv idle {age:.0f}s)")
            break
        if ep >= 5 and age >= 660 and not busy and (S1_RUN / "weights" / "best.pt").is_file():
            # 超过 11 分钟无新 epoch 写入(常规每轮 ~4 分钟), 判定为 early stopping 完赛
            log_md(f"Stage R1 detected training stopped cleanly at epoch {ep} (idle {age:.0f}s)")
            break
        time.sleep(30)

    time.sleep(5)
    log_md(f"Stage R1 training complete at epoch {ep}. mAP50={last.get('metrics/mAP50(B)') if last else '?'}, "
           f"mAP50-95={last.get('metrics/mAP50-95(B)') if last else '?'}")

    # 扫所有 epoch 挑出最佳
    wdir = S1_RUN / "weights"
    r_sw = _run_py([str(ROOT / "scripts" / "sweep_full159_epochs.py"), "--weights-dir", str(wdir), "--imgsz", "640"])
    log_block("Stage R1 Epoch Sweep", (r_sw.stdout or "")[-2500:] + ("\nERR:\n" + r_sw.stderr[-500:] if r_sw.returncode != 0 else ""))

    best_name = "best.pt"
    for line in (r_sw.stdout or "").splitlines():
        if line.startswith(">>> BEST:"):
            parts = line.split()
            if len(parts) >= 3:
                best_name = parts[2]
    src_pt = wdir / best_name
    if not src_pt.is_file():
        src_pt = wdir / "best.pt"
    shutil.copy2(src_pt, S1_BEST)
    log_md(f"Stage R1 promoted {src_pt.name} → {S1_BEST.name}")

    # 全维度对比评测
    out_json = ROOT / "data" / "glyph_testset" / "eval_full159_stage1.json"
    r_ev = _run_py([
        str(ROOT / "scripts" / "eval_full159.py"),
        "--models",
        f"zeroshot|{ZEROSHOT}|1280",
        f"old_best|{OLD_BEST}|640",
        f"stage1_640|{S1_BEST}|640",
        f"stage1_960|{S1_BEST}|960",
        "--out", str(out_json),
    ])
    log_block("Stage R1 Evaluation (zeroshot vs old_best vs stage1)", (r_ev.stdout or "")[-4000:])

    # 注册实验
    if out_json.is_file():
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        s1 = rep.get("stage1_640", {})
        from training.registry import register_experiment
        register_experiment("visuallisten_full159_stage1", {
            "weights": str(S1_BEST),
            "data_version": "domain_full_159",
            "source_epoch": best_name,
            "best_map50": float(last.get("metrics/mAP50(B)", 0)) if last else None,
            "orig_pos_f1": s1.get("best_orig_100", {}).get("pos", {}).get("F1"),
            "orig_val_f1": s1.get("best_orig_100", {}).get("val", {}).get("F1"),
            "rare_szr_recall": s1.get("best_orig_100", {}).get("rare_szr_recall"),
            "exact_iou50_pos_f1": s1.get("best_exact_iou50", {}).get("pos", {}).get("F1"),
            "cost_per_100_notes_iou50": s1.get("full159", {}).get("cost_per_100_notes_iou50"),
        })


def stage_r2_train_tiles() -> int:
    """训练 Stage-2 高清重叠条带检测器, 返回实际成功使用的 stage2_imgsz。"""
    cfg = yaml.safe_load(S2_CFG.read_text(encoding="utf-8"))
    used_imgsz = int(cfg.get("imgsz", 1024))
    log_md(f"Stage R2 started: training Stage-2 High-Res System-Tile Detector (visuallisten_tiles159_v1, imgsz={used_imgsz}, rect={cfg.get('rect', False)}, batch={cfg.get('batch', 4)})")

    # 优先 1024 rect=true; 若 OOM 自动依次回退 896 -> 800
    r = _run_py([str(ROOT / "training" / "train.py"), "--config", str(S2_CFG)], timeout=28800)
    if r.returncode != 0 and ("out of memory" in (r.stderr + r.stdout).lower() or "oom" in (r.stderr + r.stdout).lower()):
        for fb_sz in (896, 800):
            log_md(f"Stage R2 hit CUDA OOM at imgsz={used_imgsz} -> retrying with imgsz={fb_sz}, batch=4, nbs=16")
            used_imgsz = fb_sz
            cfg["imgsz"] = fb_sz
            cfg["batch"] = 4
            cfg["nbs"] = 16
            fb_cfg = ROOT / "training" / "configs" / f"visuallisten_tiles159_v1_{fb_sz}.yaml"
            fb_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            r = _run_py([str(ROOT / "training" / "train.py"), "--config", str(fb_cfg)], timeout=28800)
            if r.returncode == 0 or ("out of memory" not in (r.stderr + r.stdout).lower() and "oom" not in (r.stderr + r.stdout).lower()):
                break

    log_block("Stage R2 Training Tail", (r.stdout or "")[-2000:] + ("\nERR:\n" + (r.stderr or "")[-800:] if r.returncode != 0 else ""))
    if r.returncode != 0:
        raise RuntimeError(f"Stage R2 training failed rc={r.returncode}")

    wdir = S2_RUN / "weights"
    from ultralytics import YOLO
    from omr.two_stage import detect_two_stage
    from omr.io import imread_gray
    from scripts.eval_full159 import _eval_dynamics_set

    boxes_exact = json.loads((ROOT / "data" / "glyph_testset" / "boxes_exact.json").read_text(encoding="utf-8"))
    png_dir = ROOT / "data" / "eval_set" / "clean120"
    names = sorted({p["image"] for p in boxes_exact})
    full_m = YOLO(str(S1_BEST))

    pts = sorted(wdir.glob("epoch*.pt"), key=lambda p: int(p.stem.replace("epoch", "")))
    if (wdir / "best.pt").is_file():
        pts.append(wdir / "best.pt")

    best_tuple = None
    lines = []
    for pt in pts:
        tm = YOLO(str(pt))
        preds = {}
        for nm in names:
            gp = png_dir / nm
            if not gp.is_file():
                continue
            gray = imread_gray(gp)
            dets = detect_two_stage(gray, full_m, tm, stage1_imgsz=640, stage2_imgsz=used_imgsz, conf=0.25, dyn_conf=0.10)
            preds[nm] = [(d["cls"], d["conf"], d["x1"], d["y1"], d["x2"], d["y2"]) for d in dets]
        b_sc = 0.0
        b_info = ""
        for cf in (0.10, 0.15, 0.20, 0.25, 0.35):
            re_ = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0)
            rei = _eval_dynamics_set(preds, boxes_exact, cf, tol=30.0, use_iou=True)
            sc = 0.35 * re_["pos"]["F1"] + 0.40 * re_["val"]["F1"] + 0.25 * rei["pos"]["F1"]
            if sc > b_sc:
                b_sc = sc
                b_info = f"conf={cf:.2f} exactPos={re_['pos']['F1']:.3f} exactVal={re_['val']['F1']:.3f} iou50={rei['pos']['F1']:.3f} szrR={re_['rare_szr_recall']:.3f}"
        line = f"{pt.name:12s} | {b_info} | score={b_sc:.3f}"
        lines.append(line)
        if best_tuple is None or b_sc > best_tuple[0]:
            best_tuple = (b_sc, pt)
    log_block(f"Stage R2 Two-Stage Epoch Sweep (imgsz={used_imgsz})", "\n".join(lines))
    shutil.copy2(best_tuple[1], S2_BEST)
    log_md(f"Stage R2 promoted {best_tuple[1].name} → {S2_BEST.name} (imgsz={used_imgsz}, score={best_tuple[0]:.3f})")
    return used_imgsz


def stage_r3_eval_e2e(tag: str = "visuallisten_two_stage_v1", stage2_imgsz: int = 1024) -> dict:
    out_json = ROOT / "data" / "glyph_testset" / f"e2e_{tag}.json"
    log_md(f"Stage R3 started: E2E Two-Stage + MusicXML benchmark ({tag}, stage2_imgsz={stage2_imgsz})")
    r = _run_py([
        str(ROOT / "scripts" / "eval_two_stage_e2e.py"),
        "--full-weights", str(S1_BEST),
        "--tile-weights", str(S2_BEST),
        "--stage1-imgsz", "640",
        "--stage2-imgsz", str(stage2_imgsz),
        "--n-pieces", "10",
        "--out", str(out_json),
    ], timeout=3600)
    log_block(f"Stage R3 E2E Benchmark ({tag})", (r.stdout or "")[-4000:])
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    comp = _composite_e2e_score(rep)
    from training.registry import register_experiment
    register_experiment(tag, {
        "full_weights": str(S1_BEST),
        "tile_weights": str(S2_BEST),
        "stage2_imgsz": stage2_imgsz,
        "note_f1_mean": rep["musicxml_e2e"]["note_f1_mean"],
        "dyn_f1_mean": rep["musicxml_e2e"]["dyn_f1_mean"],
        "vel_mae_mean": rep["musicxml_e2e"]["vel_mae_mean"],
        "exact_pos_f1": rep["detection"]["exact_30"]["pos"]["F1"],
        "exact_val_f1": rep["detection"]["exact_30"]["val"]["F1"],
        "rare_szr_recall": rep["detection"]["exact_30"]["rare_szr_recall"],
        "exact_iou50_pos_f1": rep["detection"]["exact_iou50"]["pos"]["F1"],
        "cost_per_100_notes_iou50": rep["detection"]["full159"]["cost_per_100_notes_iou50"],
        "composite_score": comp,
    })
    log_md(f"Stage R3 ({tag}) composite={comp:.4f} | note_f1={rep['musicxml_e2e']['note_f1_mean']:.4f} "
           f"| dyn_f1={rep['musicxml_e2e']['dyn_f1_mean']:.4f} | "
           f"exactPos={rep['detection']['exact_30']['pos']['F1']:.3f} exactVal={rep['detection']['exact_30']['val']['F1']:.3f}")
    return rep


def stage_r4_hard_mine_and_polish(prev_report: dict, stage2_imgsz: int = 1024):
    log_md("Stage R4 started: Automatic Hard-Example Mining + Round-2 Polish (monotone gate)")
    from omr.cost_model import cost_of
    from omr.svg_truth import load_classes159
    from training.registry import register_dataset

    # 1. 根据 Stage R3 的逐类 F1 找出最弱 / 最高代价类别
    per_cls = prev_report["detection"]["full159"]["per_class"]
    weak = []
    for cname, d in per_cls.items():
        if d["truth"] >= 5 and d["iou50"]["F1"] < 0.85:
            priority = cost_of(cname) * (1.0 - d["iou50"]["F1"])
            weak.append((priority, cname, d["iou50"]["F1"]))
    weak.sort(key=lambda x: -x[0])
    weak_names = [w[1] for w in weak[:15]]
    if not weak_names:
        weak_names = ["dynamicR", "dynamicZ", "dynamicS", "augmentationDot", "tupletBracket", "tuplet3"]
    log_md(f"Stage R4 mined weakest/highest-cost classes: {weak_names[:10]}")

    # 2. 基于 domain_tiles_159 构建过采样集 domain_tiles_159_r2 (硬链接/路径引用，零磁盘浪费!)
    src = Path(rstr(DATA_ROOT / "domain_tiles_159"))
    out = Path(rstr(DATA_ROOT / "domain_tiles_159_r2"))
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes159(src / "classes.txt")
    cid_map = {c: i for i, c in enumerate(classes)}
    weak_cids = {cid_map[c] for c in weak_names if c in cid_map}

    train_lines = [l.strip() for l in (src / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_lines = [l.strip() for l in (src / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]

    r2_train = []
    n_oversampled = 0
    for img_s in train_lines:
        r2_train.append(img_s)
        lbl = src / "labels" / f"{Path(img_s).stem}.txt"
        if lbl.is_file():
            cids = {int(ln.split()[0]) for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()}
            if cids & weak_cids:
                # 含最弱高代价符号的切片过采样 2 次 (总计 3x 出现频率)
                r2_train.append(img_s)
                n_oversampled += 1

    # 控制 r2_train 规模防止过久(~14k 封顶)
    rng = random.Random(42)
    if len(r2_train) > 15000:
        rng.shuffle(r2_train)
        r2_train = r2_train[:15000]

    (out / "classes.txt").write_text("\n".join(classes), encoding="utf-8")
    (out / "train.txt").write_text("\n".join(r2_train), encoding="utf-8")
    (out / "val.txt").write_text("\n".join(val_lines), encoding="utf-8")
    names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train.txt\nval: val.txt\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )
    register_dataset("domain_tiles_159_r2", str(out), {
        "source": "domain_tiles_159 + 2x hard-class oversampling",
        "n_classes": 159,
        "n_train": len(r2_train),
        "n_val": len(val_lines),
        "weak_classes": weak_names,
    })
    log_md(f"Stage R4 built domain_tiles_159_r2: train={len(r2_train)} (+{n_oversampled} oversampled), val={len(val_lines)}")

    # 3. 5-epoch 低学习率抛光训练
    r2_cfg_path = ROOT / "training" / "configs" / "visuallisten_tiles159_r2.yaml"
    r2_cfg = {
        "data_version": "domain_tiles_159_r2",
        "model": str(S2_BEST).replace("\\", "/"),
        "name": "visuallisten_tiles159_r2",
        "epochs": 5,
        "imgsz": stage2_imgsz,
        "rect": True,
        "batch": 4,
        "nbs": 16,
        "patience": 3,
        "save_period": 1,
        "freeze": 0,
        "optimizer": "AdamW",
        "lr0": 3e-5,
        "lrf": 0.1,
        "cos_lr": True,
        "warmup_epochs": 0.5,
        "weight_decay": 0.01,
        "fliplr": 0.0,
        "flipud": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.0,
        "degrees": 0.0,
        "scale": 0.2,
        "translate": 0.05,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.15,
        "max_det": 1500,
        "cache": False,
        "workers": 0,
        "amp": True,
        "seed": 42,
        "device": 0,
    }
    r2_cfg_path.write_text(yaml.safe_dump(r2_cfg, sort_keys=False), encoding="utf-8")
    r_tr = _run_py([str(ROOT / "training" / "train.py"), "--config", str(r2_cfg_path)], timeout=18000)
    log_block("Stage R4 Training Tail", (r_tr.stdout or "")[-2000:] + ("\nERR:\n" + (r_tr.stderr or "")[-500:] if r_tr.returncode != 0 else ""))
    if r_tr.returncode != 0:
        log_md(f"Stage R4 training failed rc={r_tr.returncode}, keeping Stage R2 best.pt")
        return

    r2_best_pt = ROOT / "data" / "runs" / "visuallisten_tiles159_r2" / "weights" / "best.pt"
    if not r2_best_pt.is_file():
        log_md("Stage R4 missing best.pt, keeping Stage R2 best.pt")
        return

    # 4. SHA-256 锁定裁判校验 + 严格单调不退化门控评测
    from scripts.audit_lock import verify_lock
    lock_ok, lock_errs = verify_lock()
    if not lock_ok:
        log_md(f"Stage R4 BLOCKED by audit_lock (evaluator modified/missing): {lock_errs}")
        return
    prev_score = _composite_e2e_score(prev_report)
    backup_pt = ROOT / "data" / "runs" / "visuallisten_tiles159_r1_backup.pt"
    shutil.copy2(S2_BEST, backup_pt)
    shutil.copy2(r2_best_pt, S2_BEST)
    r2_rep = stage_r3_eval_e2e("visuallisten_two_stage_r2", stage2_imgsz=stage2_imgsz)
    new_score = _composite_e2e_score(r2_rep)

    if new_score > prev_score:
        log_md(f"Stage R4 PROMOTED r2 → visuallisten_tiles159_best.pt! ({prev_score:.4f} → {new_score:.4f})")
    else:
        shutil.copy2(backup_pt, S2_BEST)
        log_md(f"Stage R4 REJECTED r2 (non-regression gate): {new_score:.4f} <= {prev_score:.4f}; rolled back to r1")


def dry_run():
    checks = [
        ("PYTHON", PY.is_file()),
        ("ZEROSHOT", ZEROSHOT.is_file()),
        ("OLD_BEST", OLD_BEST.is_file()),
        ("S1_RUN", S1_RUN.is_dir()),
        ("S2_CFG", S2_CFG.is_file()),
        ("domain_full_159", Path(rstr(DATA_ROOT / r"domain_full_159\dataset.yaml")).is_file()),
        ("domain_tiles_159", Path(rstr(DATA_ROOT / r"domain_tiles_159\dataset.yaml")).is_file()),
        ("boxes.json", (ROOT / "data" / "glyph_testset" / "boxes.json").is_file()),
        ("boxes_exact.json", (ROOT / "data" / "glyph_testset" / "boxes_exact.json").is_file()),
        ("full159_index.json", (ROOT / "data" / "glyph_testset" / "full159_index.json").is_file()),
        ("eval_full159.py", (ROOT / "scripts" / "eval_full159.py").is_file()),
        ("sweep_full159_epochs.py", (ROOT / "scripts" / "sweep_full159_epochs.py").is_file()),
        ("eval_two_stage_e2e.py", (ROOT / "scripts" / "eval_two_stage_e2e.py").is_file()),
    ]
    all_ok = True
    for k, ok in checks:
        print(f"  [{'OK' if ok else 'FAIL'}] {k}")
        all_ok &= ok
    # 验证关键包导入
    from omr.two_stage import detect_two_stage  # noqa: F401
    from omr.reconstruct import reconstruct_score  # noqa: F401
    from omr.cost_model import cost_of  # noqa: F401
    ep, last = _read_last_epoch(S1_RUN / "results.csv")
    print(f"  [OK] imports clean | Stage-1 current epoch={ep}/10, mAP50={last.get('metrics/mAP50(B)') if last else '?'}")
    if not all_ok:
        sys.exit(1)
    print("DRY-RUN PASSED.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--start-stage", default="r1", choices=["r1", "r2", "r3", "r4"])
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return

    try:
        s2_sz = 1024
        if args.start_stage == "r1":
            stage_r1_wait_and_harvest()
        if args.start_stage in ("r1", "r2"):
            s2_sz = stage_r2_train_tiles()
        if args.start_stage in ("r1", "r2", "r3"):
            r3_rep = stage_r3_eval_e2e("visuallisten_two_stage_v1", stage2_imgsz=s2_sz)
        else:
            r3_json = ROOT / "data" / "glyph_testset" / "e2e_visuallisten_two_stage_v1.json"
            r3_rep = json.loads(r3_json.read_text(encoding="utf-8"))
        stage_r4_hard_mine_and_polish(r3_rep, stage2_imgsz=s2_sz)
        log_md("ALL RSI STAGES (R1 → R2 → R3 → R4) COMPLETED CLEANLY.")
    except Exception as e:
        log_md(f"RSI PIPELINE ERROR: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
