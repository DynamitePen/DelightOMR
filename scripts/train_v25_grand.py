"""train_v25_grand.py — 训练并评测 DelightOMR v2.5 大谱表左右手联合视觉序列模型。

特性:
- 纵向拼接 (1, 256, W) 双谱表输入（RH 上 128 行 + LH 下 128 行，同宽 W 像素级对齐）;
- 同步水平抖动 (dl/dr/sx 共同作用于 RH 与 LH，严保左右手纵向拍位对齐) + 每行独立垂直抖动;
- Prompt 长度为 5 ([<BOS>, CLEF_R, CLEF_L, KEY, TS])，损失仅计算 [<RH>, ..., <LH>, ..., <EOS>];
- 支持从 delightomr_v2_pro_robust_best.pt 1-to-1 无损热启动 (--warm-start-v2);
- 周期性在未见过的 forever_test 大谱表小节对上评测:
  tf_tok_acc / exact_grand_acc / rh_strict_f1 / lh_strict_f1 / joint_strict_f1 / both_beat_ok_rate。
"""
from __future__ import annotations
from omr.paths import DATA_ROOT, PROJECT_ROOT  # noqa: E402

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr.v2_tokenizer import Vocab, decode_measure, quantize_ql  # noqa: E402
from omr.v25_grand import (  # noqa: E402
    GRAND_PROMPT_LEN,
    GrandMeasureSeqNet,
    grand_beat_sums,
    split_grand_tokens,
)

DATA_ROOT = Path(rstr(DATA_ROOT / "delightomr_v25_grand"))
OUT_CKPT = ROOT / "data" / "runs" / "delightomr_v25_grand_best.pt"
OUT_REPORT = DATA_ROOT / "grand_eval_report.json"


def _read_gray(path_s: str) -> np.ndarray:
    arr = np.fromfile(path_s, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return im if im is not None else np.full((128, 128), 255, dtype=np.uint8)


def _vshift(im: np.ndarray, dy: int) -> np.ndarray:
    if dy > 0:
        return np.pad(im[:-dy, :], ((dy, 0), (0, 0)), constant_values=255)
    if dy < 0:
        return np.pad(im[-dy:, :], ((0, -dy), (0, 0)), constant_values=255)
    return im


class GrandMeasureDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        vocab: Vocab,
        max_len: int = 240,
        max_w: int = 640,
        augment: bool = False,
        crop_jitter: bool = False,
    ):
        self.recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.vocab = vocab
        self.max_len = max_len
        self.max_w = max_w
        self.augment = augment
        self.crop_jitter = crop_jitter

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        im_r = _read_gray(r["img_rh"])
        im_l = _read_gray(r["img_lh"])
        # Align RH and LH to shared horizontal width so pixel column x matches identically
        w_target = min(self.max_w, max(im_r.shape[1], im_l.shape[1], 24))
        if im_r.shape[1] != w_target:
            im_r = cv2.resize(im_r, (w_target, 128), interpolation=cv2.INTER_LINEAR)
        if im_l.shape[1] != w_target:
            im_l = cv2.resize(im_l, (w_target, 128), interpolation=cv2.INTER_LINEAR)

        if self.crop_jitter and random.random() < 0.65:
            # Independent vertical jitter per staff
            im_r = _vshift(im_r, random.randint(-5, 5))
            im_l = _vshift(im_l, random.randint(-5, 5))
            # Synchronized horizontal crop/pad + scale to preserve RH<->LH alignment!
            dl = random.randint(-8, 8)
            dr = random.randint(-8, 8)
            if dl > 0:
                im_r = np.pad(im_r, ((0, 0), (dl, 0)), constant_values=255)
                im_l = np.pad(im_l, ((0, 0), (dl, 0)), constant_values=255)
            elif dl < 0 and im_r.shape[1] + dl >= 24:
                im_r = im_r[:, -dl:]
                im_l = im_l[:, -dl:]
            if dr > 0:
                im_r = np.pad(im_r, ((0, 0), (0, dr)), constant_values=255)
                im_l = np.pad(im_l, ((0, 0), (0, dr)), constant_values=255)
            elif dr < 0 and im_r.shape[1] + dr >= 24:
                im_r = im_r[:, :dr]
                im_l = im_l[:, :dr]
            sx = random.uniform(0.93, 1.07)
            nw = max(24, min(self.max_w, int(round(im_r.shape[1] * sx))))
            if nw != im_r.shape[1]:
                interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_LINEAR
                im_r = cv2.resize(im_r, (nw, 128), interpolation=interp)
                im_l = cv2.resize(im_l, (nw, 128), interpolation=interp)

        img = np.vstack([im_r, im_l])  # (256, W)
        if self.augment and random.random() < 0.35:
            alpha = random.uniform(0.90, 1.10)
            beta = random.uniform(-8.0, 8.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_t = torch.from_numpy(1.0 - img.astype(np.float32) / 255.0).unsqueeze(0)
        ids = self.vocab.encode(r["tokens"][: self.max_len])
        return img_t, torch.tensor(ids, dtype=torch.long), r["tokens"]


class _GrandCollate:
    def __init__(self, pad_id: int, horiz_stride: int = 4):
        self.pad_id = pad_id
        self.horiz_stride = int(horiz_stride)

    def __call__(self, batch):
        imgs, seqs, raw_toks = zip(*batch)
        max_w_raw = max(im.size(2) for im in imgs)
        hs = self.horiz_stride
        max_w = int(math.ceil(max_w_raw / float(hs)) * hs)
        B = len(imgs)
        padded_imgs = torch.zeros((B, 1, 256, max_w), dtype=torch.float32)
        t_mem = max_w // hs
        mem_pad = torch.ones((B, t_mem), dtype=torch.bool)
        for i, im in enumerate(imgs):
            w = im.size(2)
            padded_imgs[i, :, :, :w] = im
            valid_t = max(1, int(math.ceil(w / float(hs))))
            mem_pad[i, : min(t_mem, valid_t)] = False

        max_l = max(s.size(0) for s in seqs)
        padded_seqs = torch.full((B, max_l), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            padded_seqs[i, : s.size(0)] = s
        return padded_imgs, mem_pad, padded_seqs, raw_toks


def _note_bag_single(toks: list[str]) -> Counter:
    from music21 import chord as m21chord
    bag = Counter()
    try:
        m = decode_measure(toks, 1)
    except Exception:
        return bag
    streams = list(m.voices) if m.voices else [m]
    for s in streams[:2]:
        for el in s.notes:
            if el.duration.isGrace:
                continue
            off = round(float(el.offset), 3)
            dur = round(float(quantize_ql(el.quarterLength)), 3)
            ps = el.pitches if isinstance(el, m21chord.Chord) else [el.pitch]
            for p in ps:
                bag[(off, p.midi, dur)] += 1
    return bag


def _ts_tok_to_beats(tok: str) -> float | None:
    if not tok.startswith("TS:") or "/" not in tok:
        return None
    try:
        a, b = tok[3:].split("/", 1)
        return float(int(a)) * (4.0 / float(int(b)))
    except Exception:
        return None


@torch.no_grad()
def evaluate_grand(
    model: GrandMeasureSeqNet,
    val_ds: GrandMeasureDataset,
    vocab: Vocab,
    device: torch.device,
    batch_size: int = 16,
    decode_limit: int = 250,
    max_len: int = 240,
    beam_size: int = 1,
) -> dict:
    model.eval()
    hs = model.horiz_stride
    skip_ctx = GRAND_PROMPT_LEN - 1  # 4: skip predicting CLEF_R, CLEF_L, KEY, TS
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_GrandCollate(vocab.pad_id, hs))
    tf_ok, tf_tot = 0, 0
    for imgs, mem_pad, seqs, _raw in loader:
        imgs = imgs.to(device, non_blocking=True)
        mem_pad = mem_pad.to(device, non_blocking=True)
        seqs = seqs.to(device, non_blocking=True)
        tgt_in = seqs[:, :-1]
        tgt_out = seqs[:, 1:]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs, tgt_in, mem_pad_mask=mem_pad)
        if tgt_out.size(1) > skip_ctx:
            preds = logits[:, skip_ctx:, :].argmax(dim=-1)
            gold = tgt_out[:, skip_ctx:]
            mask = gold != vocab.pad_id
            tf_ok += int(((preds == gold) & mask).sum().item())
            tf_tot += int(mask.sum().item())
    tf_acc = tf_ok / max(tf_tot, 1)

    n_dec = min(decode_limit, len(val_ds))
    rng = random.Random(42)
    idxs = list(range(len(val_ds)))
    rng.shuffle(idxs)
    idxs = idxs[:n_dec]
    sub = torch.utils.data.Subset(val_ds, idxs)
    dloader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_GrandCollate(vocab.pad_id, hs))

    exact_ok, total_m, both_beat_ok = 0, 0, 0
    rh_hit = rh_gt = rh_hyp = 0
    lh_hit = lh_gt = lh_hyp = 0
    for imgs, mem_pad, seqs, raw_toks in dloader:
        imgs = imgs.to(device)
        mem_pad = mem_pad.to(device)
        prompt = seqs[:, :GRAND_PROMPT_LEN].to(device)
        ts_list = [_ts_tok_to_beats(t[4]) if len(t) > 4 else None for t in raw_toks]
        if beam_size > 1:
            gen_cpu = model.generate_beam_grand(
                imgs, prompt, vocab, ts_beats=ts_list, beam_size=beam_size,
                max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
            )
        else:
            gen_cpu = model.generate(
                imgs, prompt, max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
            ).cpu().tolist()
        for g_ids, gt_t, tb in zip(gen_cpu, raw_toks, ts_list):
            pred_t = vocab.decode(g_ids, stop_at_eos=True)
            total_m += 1
            if pred_t == gt_t:
                exact_ok += 1
            gt_rh, gt_lh = split_grand_tokens(gt_t)
            pr_rh, pr_lh = split_grand_tokens(pred_t)
            grb, prb = _note_bag_single(gt_rh), _note_bag_single(pr_rh)
            glb, plb = _note_bag_single(gt_lh), _note_bag_single(pr_lh)
            rh_hit += sum((grb & prb).values()); rh_gt += sum(grb.values()); rh_hyp += sum(prb.values())
            lh_hit += sum((glb & plb).values()); lh_gt += sum(glb.values()); lh_hyp += sum(plb.values())
            if tb is not None and tb > 0:
                dr, dl = grand_beat_sums(pred_t)
                if abs(dr - tb) <= 0.015 and abs(dl - tb) <= 0.015:
                    both_beat_ok += 1

    rh_f1 = 2.0 * rh_hit / max(rh_gt + rh_hyp, 1)
    lh_f1 = 2.0 * lh_hit / max(lh_gt + lh_hyp, 1)
    joint_f1 = 2.0 * (rh_hit + lh_hit) / max(rh_gt + rh_hyp + lh_gt + lh_hyp, 1)
    return {
        "tf_tok_acc": round(tf_acc, 4),
        "beam_size": beam_size,
        "n_decoded": total_m,
        "exact_grand_acc": round(exact_ok / max(total_m, 1), 4),
        "rh_strict_f1": round(rh_f1, 4),
        "lh_strict_f1": round(lh_f1, 4),
        "joint_strict_f1": round(joint_f1, 4),
        "both_beat_ok_rate": round(both_beat_ok / max(total_m, 1), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--horiz-stride", type=int, default=4)
    ap.add_argument("--data-root", type=str, default=str(DATA_ROOT))
    ap.add_argument("--max-len", type=int, default=240)
    ap.add_argument("--max-w", type=int, default=640)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--decode-limit", type=int, default=250)
    ap.add_argument("--eval-beam", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warm-start-v2", type=str, default=str(ROOT / "data" / "runs" / "delightomr_v2_pro_robust_best.pt"))
    ap.add_argument("--warm-start-v25", type=str, default="")
    ap.add_argument("--crop-jitter", action="store_true")
    ap.add_argument("--ckpt-out", type=str, default=str(OUT_CKPT))
    ap.add_argument("--report-out", type=str, default=str(OUT_REPORT))
    args = ap.parse_args()

    data_root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(data_root / "vocab.json")
    train_ds = GrandMeasureDataset(data_root / "train_grand.jsonl", vocab, max_len=args.max_len, max_w=args.max_w, augment=True, crop_jitter=args.crop_jitter)
    val_ds = GrandMeasureDataset(data_root / "val_grand.jsonl", vocab, max_len=args.max_len, max_w=args.max_w, augment=False, crop_jitter=False)
    print(
        f"DelightOMR v2.5 Grand-Staff | device={device} | data={data_root} | vocab={len(vocab)} | "
        f"train={len(train_ds)} pairs | val={len(val_ds)} pairs | crop_jitter={args.crop_jitter}",
        flush=True,
    )

    model = GrandMeasureSeqNet(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        d_model=args.d_model,
        nhead=8,
        num_decoder_layers=args.layers,
        dim_ff=args.d_model * 4,
        dropout=0.1,
        horiz_stride=args.horiz_stride,
    ).to(device)
    if args.warm_start_v25 and Path(args.warm_start_v25).is_file():
        ck_ws = torch.load(args.warm_start_v25, map_location=device, weights_only=False)
        model.load_state_dict(ck_ws["state_dict"], strict=True)
        print(f"Warm-started from v2.5: {args.warm_start_v25} (prev_val={ck_ws.get('val_metrics')})", flush=True)
    elif args.warm_start_v2 and Path(args.warm_start_v2).is_file():
        ws_info = model.warm_start_from_v2(args.warm_start_v2, device=device)
        print(f"Warm-started from v2: {args.warm_start_v2} -> {ws_info}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=_GrandCollate(vocab.pad_id, args.horiz_stride),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ga = max(1, int(args.grad_accum))
    steps_per_ep = max(1, math.ceil(len(train_loader) / float(ga)))
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, steps_per_ep)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    crit = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=float(args.label_smoothing))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    skip_ctx = GRAND_PROMPT_LEN - 1  # 4

    out_ckpt = Path(args.ckpt_out)
    out_report = Path(args.report_out)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_steps = 0.0, 0
        et0 = time.time()
        opt.zero_grad(set_to_none=True)
        for bi, (imgs, mem_pad, seqs, _raw) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            mem_pad = mem_pad.to(device, non_blocking=True)
            seqs = seqs.to(device, non_blocking=True)
            tgt_in = seqs[:, :-1]
            tgt_out = seqs[:, 1:]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs, tgt_in, mem_pad_mask=mem_pad)
                if tgt_out.size(1) <= skip_ctx:
                    continue
                loss = crit(
                    logits[:, skip_ctx:, :].reshape(-1, len(vocab)),
                    tgt_out[:, skip_ctx:].reshape(-1),
                ) / float(ga)
            scaler.scale(loss).backward()
            if bi % ga == 0 or bi == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            ep_loss += float(loss.item()) * float(ga)
            ep_steps += 1

        avg_loss = ep_loss / max(ep_steps, 1)
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "ep_sec": round(time.time() - et0, 1),
        }
        if ep % args.eval_every == 0 or ep == args.epochs:
            ev = evaluate_grand(
                model, val_ds, vocab, device,
                batch_size=args.batch_size,
                decode_limit=args.decode_limit,
                max_len=args.max_len,
                beam_size=1,
            )
            rec.update(ev)
            print(
                f"EP {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | tf_acc={ev['tf_tok_acc']:.4f} | "
                f"exact={ev['exact_grand_acc']:.4f} | RH={ev['rh_strict_f1']:.4f} LH={ev['lh_strict_f1']:.4f} "
                f"JOINT={ev['joint_strict_f1']:.4f} | beat_ok={ev['both_beat_ok_rate']:.4f} | {rec['ep_sec']:.1f}s",
                flush=True,
            )
            if ev["joint_strict_f1"] > best_f1:
                best_f1 = ev["joint_strict_f1"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "vocab_size": len(vocab),
                        "pad_id": vocab.pad_id,
                        "d_model": args.d_model,
                        "layers": args.layers,
                        "horiz_stride": args.horiz_stride,
                        "epoch": ep,
                        "val_metrics": ev,
                    },
                    str(out_ckpt),
                )
                print(f"  -> Saved BEST grand ckpt: {out_ckpt} (joint_strict_f1={best_f1:.4f})", flush=True)
        else:
            print(f"EP {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | lr={rec['lr']:.6f} | {rec['ep_sec']:.1f}s", flush=True)
        history.append(rec)

    final_beam = None
    if args.eval_beam > 1 and out_ckpt.is_file():
        ck_best = torch.load(str(out_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ck_best["state_dict"])
        final_beam = evaluate_grand(
            model, val_ds, vocab, device,
            batch_size=args.batch_size,
            decode_limit=min(400, len(val_ds)),
            max_len=args.max_len,
            beam_size=args.eval_beam,
        )
        print(f"=== FINAL BEAM-{args.eval_beam} UNSEEN EVAL === {final_beam}", flush=True)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params_M": round(n_params / 1e6, 2),
        "best_joint_strict_f1": best_f1,
        "final_beam_eval": final_beam,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {out_report}", flush=True)


if __name__ == "__main__":
    main()
