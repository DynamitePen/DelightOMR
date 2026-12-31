"""cycle_manager.py — dataset_v3 动态滚动分组（15×5% 训练 / 5×5% 测试）、外部清洗接口生效与隔离校验器。

规则:
- 75% `train_pool` 按 stratum 分层无放回切成 15 个 5% 分片 (`train_cycle_XX/shard_00..14.txt`)。
- 25% `forever_test` 按 stratum 分层无放回切成 5 个 5% 折 (`test_cycle_XX/fold_00..04.txt`) + 全量 `forever_test_all.txt`。
- 每跑完 1 步 (5%): `train_shard_cursor += 1`, `test_fold_cursor += 1`, `total_steps += 1`。
  - 每满 5 步 (`test_fold_cursor == 5`): 标记 `direction_review_due = True`，重洗并重建下一轮 `test_cycle_{idx}` (seed = 20000 + idx)。
  - 每满 15 步 (`train_shard_cursor == 15`): 重洗并重建下一轮 `train_cycle_{idx}` (seed = 10000 + idx)。
- 外部清洗 AI 写入 `cleaning_interface/overrides.jsonl` 后跑 `--apply-overrides` 立即生效，严禁跨 75/25 边界。

用法:
    python scripts/cycle_manager.py --init
    python scripts/cycle_manager.py --apply-overrides
    python scripts/cycle_manager.py --verify
    python scripts/cycle_manager.py --status
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS_ROOT = Path(rstr(DATA_ROOT / "dataset_v3"))
CYCLES_DIR = DS_ROOT / "cycles"
STATE_PATH = CYCLES_DIR / "state.json"
MANIFEST_PATH = DS_ROOT / "manifest_master.jsonl"
LOCK_PATH = DS_ROOT / "split_lock.json"
OVERRIDES_PATH = DS_ROOT / "cleaning_interface" / "overrides.jsonl"


def _sha256_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> list[dict]:
    rows = []
    for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def load_overrides() -> dict[str, dict]:
    """返回 {piece_id: latest_override_row}。"""
    ov: dict[str, dict] = {}
    if not OVERRIDES_PATH.is_file():
        return ov
    for ln in OVERRIDES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        pid = row.get("piece_id")
        if pid:
            ov[pid] = row
    return ov


def active_pieces_by_split(metas: list[dict], overrides: dict[str, dict]) -> tuple[list[dict], list[dict], list[str]]:
    train_p, test_p, dropped = [], [], []
    for m in metas:
        pid = m["piece_id"]
        rule = overrides.get(pid)
        if rule and rule.get("action") in ("drop", "quarantine"):
            dropped.append(pid)
            continue
        if m["split"] == "train_pool":
            train_p.append(m)
        elif m["split"] == "forever_test":
            test_p.append(m)
    return train_p, test_p, dropped


def _stratified_partition(pieces: list[dict], k: int, seed: int) -> list[list[dict]]:
    """按 stratum 轮转分层切分，确保每个分片性质平均且零重叠。"""
    rng = random.Random(seed)
    by_st: dict[str, list[dict]] = defaultdict(list)
    for p in pieces:
        by_st[p["stratum"]].append(p)
    buckets: list[list[dict]] = [[] for _ in range(k)]
    # 先对较大的 stratum 随机打散后轮转放入当前最小桶
    cur_idx = 0
    for st in sorted(by_st):
        arr = list(by_st[st])
        rng.shuffle(arr)
        for p in arr:
            buckets[cur_idx % k].append(p)
            cur_idx += 1
    for b in buckets:
        rng.shuffle(b)
    return buckets


def _base_stem(t: str) -> str:
    st = Path(t).stem
    for suf in ("_scan", "_szr"):
        if st.endswith(suf):
            st = st[: -len(suf)]
    return st


def _load_tile_exclusions() -> set[str]:
    """cleaning_interface/tile_exclusions.jsonl: 逐 tile 剔除(仅作用于训练 shard; 变体 _scan/_szr 随基础 tile 一并剔除)。"""
    fp = DS_ROOT / "cleaning_interface" / "tile_exclusions.jsonl"
    out: set[str] = set()
    if fp.is_file():
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    out.add(json.loads(ln)["stem"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return out


_TILE_EXCL: set[str] = _load_tile_exclusions()

def _write_cycle(prefix: str, cycle_idx: int, buckets: list[list[dict]], seed: int, file_prefix: str, clean_only: bool = False) -> dict:
    cdir = CYCLES_DIR / f"{prefix}_{cycle_idx:02d}"
    cdir.mkdir(parents=True, exist_ok=True)
    # 清理旧文件
    for old in cdir.glob(f"{file_prefix}_*.txt"):
        old.unlink()
    summary = {
        "cycle_idx": cycle_idx,
        "seed": seed,
        "n_groups": len(buckets),
        "clean_only": bool(clean_only),
        "groups": [],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    rng = random.Random(seed + 999)
    for i, grp in enumerate(buckets):
        tiles = []
        st_cnt = Counter()
        for p in grp:
            ptiles = [t for t in p["tiles"] if not (clean_only and Path(t).stem.endswith("_scan"))]
            if _TILE_EXCL:
                ptiles = [t for t in ptiles if _base_stem(t) not in _TILE_EXCL]
            tiles.extend(ptiles)
            st_cnt[p["stratum"]] += 1
        if file_prefix == "shard":
            rng.shuffle(tiles)
        else:
            tiles.sort()
        fp = cdir / f"{file_prefix}_{i:02d}.txt"
        fp.write_text("\n".join(tiles), encoding="utf-8")
        summary["groups"].append({
            "index": i,
            "path": str(fp.resolve()),
            "pieces": len(grp),
            "tiles": len(tiles),
            "piece_ids": sorted(p["piece_id"] for p in grp),
            "strata": dict(sorted(st_cnt.items())),
        })
    (cdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_forever_test_all(test_pieces: list[dict]) -> Path:
    all_tiles = []
    for p in sorted(test_pieces, key=lambda x: x["piece_id"]):
        all_tiles.extend(sorted(t for t in p["tiles"] if _base_stem(t) not in _TILE_EXCL))
    fp = CYCLES_DIR / "forever_test_all.txt"
    fp.write_text("\n".join(all_tiles), encoding="utf-8")
    return fp


def _load_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def _save_state(st: dict) -> None:
    CYCLES_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def init_cycles(clean_only: bool = False) -> dict:
    metas = load_manifest()
    overrides = load_overrides()
    train_p, test_p, dropped = active_pieces_by_split(metas, overrides)
    tr_seed = 10000
    te_seed = 20000
    tr_buckets = _stratified_partition(train_p, 15, tr_seed)
    te_buckets = _stratified_partition(test_p, 5, te_seed)
    tr_sum = _write_cycle("train_cycle", 0, tr_buckets, tr_seed, "shard", clean_only=clean_only)
    te_sum = _write_cycle("test_cycle", 0, te_buckets, te_seed, "fold", clean_only=True)
    all_fp = _write_forever_test_all(test_p)

    state = {
        "total_steps": 0,
        "train_cycle_idx": 0,
        "train_shard_cursor": 0,
        "test_cycle_idx": 0,
        "test_fold_cursor": 0,
        "direction_review_due": False,
        "clean_only": bool(clean_only),
        "active_train_pieces": len(train_p),
        "active_test_pieces": len(test_p),
        "dropped_by_overrides": len(dropped),
        "forever_test_all": str(all_fp.resolve()),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _save_state(state)
    print(
        f"Cycles initialized (clean_only={clean_only}): train_cycle_00 (15 shards, {len(train_p)} pieces, "
        f"avg {sum(g['tiles'] for g in tr_sum['groups']) / 15:.0f} tiles/shard) | "
        f"test_cycle_00 (5 folds, {len(test_p)} pieces, "
        f"avg {sum(g['tiles'] for g in te_sum['groups']) / 5:.0f} tiles/fold)"
    )
    return state


def apply_overrides(clean_only: bool | None = None) -> dict:
    if not STATE_PATH.is_file():
        return init_cycles(clean_only=bool(clean_only))
    st = _load_state()
    if clean_only is not None:
        st["clean_only"] = bool(clean_only)
    eff_clean = bool(st.get("clean_only", False))
    metas = load_manifest()
    overrides = load_overrides()
    train_p, test_p, dropped = active_pieces_by_split(metas, overrides)
    tr_idx = st["train_cycle_idx"]
    te_idx = st["test_cycle_idx"]
    _write_cycle("train_cycle", tr_idx, _stratified_partition(train_p, 15, 10000 + tr_idx), 10000 + tr_idx, "shard", clean_only=eff_clean)
    _write_cycle("test_cycle", te_idx, _stratified_partition(test_p, 5, 20000 + te_idx), 20000 + te_idx, "fold", clean_only=True)
    _write_forever_test_all(test_p)
    st["active_train_pieces"] = len(train_p)
    st["active_test_pieces"] = len(test_p)
    st["dropped_by_overrides"] = len(dropped)
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _save_state(st)
    print(f"Overrides applied (clean_only={eff_clean}): dropped={len(dropped)} | active train={len(train_p)}, test={len(test_p)}")
    return st


def get_current_paths() -> tuple[dict, Path, Path, Path]:
    st = _load_state()
    tr_path = CYCLES_DIR / f"train_cycle_{st['train_cycle_idx']:02d}" / f"shard_{st['train_shard_cursor']:02d}.txt"
    te_path = CYCLES_DIR / f"test_cycle_{st['test_cycle_idx']:02d}" / f"fold_{st['test_fold_cursor']:02d}.txt"
    all_path = Path(st["forever_test_all"])
    return st, tr_path, te_path, all_path


def advance_after_step() -> dict:
    st = _load_state()
    st["total_steps"] += 1
    st["train_shard_cursor"] += 1
    st["test_fold_cursor"] += 1
    st["direction_review_due"] = False

    metas = load_manifest()
    overrides = load_overrides()
    train_p, test_p, dropped = active_pieces_by_split(metas, overrides)
    st["active_train_pieces"] = len(train_p)
    st["active_test_pieces"] = len(test_p)
    st["dropped_by_overrides"] = len(dropped)

    if st["test_fold_cursor"] >= 5:
        st["direction_review_due"] = True
        st["test_cycle_idx"] += 1
        st["test_fold_cursor"] = 0
        te_seed = 20000 + st["test_cycle_idx"]
        _write_cycle("test_cycle", st["test_cycle_idx"], _stratified_partition(test_p, 5, te_seed), te_seed, "fold")
        print(f"[RE-GROUP] test_cycle_{st['test_cycle_idx']:02d} generated (seed={te_seed}, direction_review_due=True)")

    if st["train_shard_cursor"] >= 15:
        st["train_cycle_idx"] += 1
        st["train_shard_cursor"] = 0
        tr_seed = 10000 + st["train_cycle_idx"]
        _write_cycle("train_cycle", st["train_cycle_idx"], _stratified_partition(train_p, 15, tr_seed), tr_seed, "shard", clean_only=bool(st.get("clean_only", False)))
        print(f"[RE-GROUP] train_cycle_{st['train_cycle_idx']:02d} generated (seed={tr_seed})")

    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _save_state(st)
    return st


def verify_isolation() -> tuple[bool, list[str]]:
    errors = []
    if not LOCK_PATH.is_file() or not MANIFEST_PATH.is_file():
        return False, ["Missing split_lock.json or manifest_master.jsonl"]
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    metas = load_manifest()

    # 1. Verify manifest & lock SHA-256
    if _file_sha256(MANIFEST_PATH) != lock["manifest_master_sha256"]:
        errors.append("manifest_master.jsonl SHA-256 mismatch vs split_lock.json")

    train_m = [m for m in metas if m["split"] == "train_pool"]
    test_m = [m for m in metas if m["split"] == "forever_test"]
    train_ids = sorted(m["piece_id"] for m in train_m)
    test_ids = sorted(m["piece_id"] for m in test_m)
    train_wgs = sorted({m["work_group"] for m in train_m})
    test_wgs = sorted({m["work_group"] for m in test_m})

    if _sha256_obj(train_ids) != lock["train_ids_sha256"]:
        errors.append("train_piece_ids SHA-256 mismatch vs split_lock.json")
    if _sha256_obj(test_ids) != lock["test_ids_sha256"]:
        errors.append("forever_test_piece_ids SHA-256 mismatch vs split_lock.json")

    # 2. Piece overlap == 0
    pid_ov = sorted(set(train_ids) & set(test_ids))
    if pid_ov:
        errors.append(f"piece_id overlap: {pid_ov[:5]}")

    # 3. work_group overlap == 0
    wg_ov = sorted(set(train_wgs) & set(test_wgs))
    if wg_ov:
        errors.append(f"work_group overlap: {wg_ov[:5]}")

    # 4. Zero _scan / _szr tiles in forever_test
    bad_tiles = []
    for m in test_m:
        for tp in m["tiles"]:
            name = Path(tp).stem
            if name.endswith("_scan") or name.endswith("_szr"):
                bad_tiles.append(name)
    if bad_tiles:
        errors.append(f"Augmented tiles leaked into forever_test: {len(bad_tiles)} (e.g. {bad_tiles[:5]})")

    # 5. Zero eval_pinned in train_pool
    eval_leaks = [m["piece_id"] for m in train_m if m.get("eval_pinned") or m["source"] == "eval_pinned"]
    if eval_leaks:
        errors.append(f"eval_pinned pieces leaked into train_pool: {eval_leaks[:10]}")

    # 5b. 跨 split 同作品孪生版本(旋律指纹包含度>=0.75; 由 scripts/audit_twins.py 生成)必须为 0
    tp_path = DS_ROOT / "cleaning_interface" / "twin_pairs.jsonl"
    if tp_path.is_file():
        ov_now = load_overrides()
        dead = {pid for pid, r in ov_now.items() if r.get("action") in ("drop", "quarantine")}
        split_of = {m["piece_id"]: m["split"] for m in metas}
        leaks = []
        for ln in tp_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            p = json.loads(ln)
            if p["containment"] < 0.75 or p["a"] in dead or p["b"] in dead:
                continue
            if split_of.get(p["a"]) != split_of.get(p["b"]):
                leaks.append((p["a"], p["b"]))
        if leaks:
            errors.append(f"cross-split twin works still active: {len(leaks)} pairs (e.g. {leaks[:3]})")

    # 6. Verify current cycle shard/fold balance and zero overlap
    if STATE_PATH.is_file():
        st = _load_state()
        for prefix, idx, expected_k in (
            ("train_cycle", st["train_cycle_idx"], 15),
            ("test_cycle", st["test_cycle_idx"], 5),
        ):
            sp = CYCLES_DIR / f"{prefix}_{idx:02d}" / "summary.json"
            if not sp.is_file():
                errors.append(f"Missing cycle summary: {sp}")
                continue
            csum = json.loads(sp.read_text(encoding="utf-8"))
            seen_pids = set()
            sizes = []
            for g in csum["groups"]:
                gp = set(g["piece_ids"])
                if seen_pids & gp:
                    errors.append(f"Overlap within {prefix}_{idx:02d} group {g['index']}")
                seen_pids |= gp
                sizes.append(g["pieces"])
            if len(csum["groups"]) != expected_k:
                errors.append(f"{prefix}_{idx:02d} has {len(csum['groups'])} groups, expected {expected_k}")
            if sizes and max(sizes) - min(sizes) > 2:
                errors.append(f"{prefix}_{idx:02d} piece counts imbalanced: min={min(sizes)}, max={max(sizes)}")
            # Ensure no forever_test piece appears in train_cycle and vice versa
            if prefix == "train_cycle" and (seen_pids & set(test_ids)):
                errors.append("forever_test piece appeared inside train_cycle!")
            if prefix == "test_cycle" and (seen_pids & set(train_ids)):
                errors.append("train_pool piece appeared inside test_cycle!")

    return len(errors) == 0, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--apply-overrides", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--advance", action="store_true")
    ap.add_argument("--clean-only", action="store_true", help="Exclude *_scan augmented tiles from train cycles")
    args = ap.parse_args()

    if args.init:
        init_cycles(clean_only=args.clean_only)
    if args.apply_overrides:
        apply_overrides(clean_only=True if args.clean_only else None)
    if args.advance:
        st = advance_after_step()
        print(json.dumps(st, ensure_ascii=False, indent=2))
    if args.status:
        if not STATE_PATH.is_file():
            print("Not initialized. Run --init.")
        else:
            st, tr_p, te_p, all_p = get_current_paths()
            print(json.dumps(st, ensure_ascii=False, indent=2))
            print(f"Next train shard: {tr_p}")
            print(f"Next test fold:   {te_p}")
            print(f"Full 25% test:    {all_p}")
    if args.verify:
        ok, errs = verify_isolation()
        if ok:
            print("ISOLATION OK")
            sys.exit(0)
        print("ISOLATION FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)


if __name__ == "__main__":
    main()



