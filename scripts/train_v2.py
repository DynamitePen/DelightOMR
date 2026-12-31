"""train_v2.py — 训练并严格评测 DelightOMR v2 单小节端到端视觉序列模型 (MVP)。

特性:
- 读取 D:/omr_data/delightomr_v2/{train_measures.jsonl, val_measures.jsonl, vocab.json};
- Prompt-conditioned 训练: 仅在 [<V1>, ..., <EOS>] 内容 token 上计算 CrossEntropyLoss
  (跳过 <BOS>, CLEF:*, KEY:*, TS:* 已知上下文 token);
- Batch 动态右补白到 batch 最大宽度 + memory_key_padding_mask;
- AMP FP16 + AdamW + 余弦退火 + label_smoothing=0.05;
- 定期在未见过的 forever_test 小节上做贪心解码, 统计:
  1) Exact Measure Match Rate;
  2) music21 严格音符级 F1 (offset, midi, dur);
  3) Token Accuracy (teacher-forced)。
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

from omr.v2_model import MeasureSeqNet  # noqa: E402
from omr.v2_tokenizer import Vocab, decode_measure, quantize_ql  # noqa: E402

DATA_ROOT = Path(rstr(DATA_ROOT / "delightomr_v2"))
OUT_CKPT = ROOT / "data" / "runs" / "delightomr_v2_mvp_best.pt"
OUT_REPORT = DATA_ROOT / "mvp_eval_report.json"


class MeasureDataset(Dataset):
    def __init__(self, jsonl_path: Path, vocab: Vocab, max_len: int = 160, augment: bool = False, crop_jitter: bool = False):
        self.recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment
        self.crop_jitter = crop_jitter

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        arr = np.fromfile(r["img"], dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((128, 128), 255, dtype=np.uint8)
        if self.crop_jitter and random.random() < 0.65:
            # 模拟 Stage-1/2 整页检测裁切误差(±6px 垂直偏移, ±8px 左右裁切/白边, 0.93..1.07 水平字距缩放)
            h_i, w_i = img.shape
            dy = random.randint(-6, 6)
            if dy > 0:
                img = np.pad(img[:-dy, :], ((dy, 0), (0, 0)), constant_values=255)
            elif dy < 0:
                img = np.pad(img[-dy:, :], ((0, -dy), (0, 0)), constant_values=255)
            dl = random.randint(-8, 8)
            dr = random.randint(-8, 8)
            if dl > 0:
                img = np.pad(img, ((0, 0), (dl, 0)), constant_values=255)
            elif dl < 0 and w_i + dl >= 24:
                img = img[:, -dl:]
            if dr > 0:
                img = np.pad(img, ((0, 0), (0, dr)), constant_values=255)
            elif dr < 0 and img.shape[1] + dr >= 24:
                img = img[:, :dr]
            sx = random.uniform(0.93, 1.07)
            nw = max(24, min(640, int(round(img.shape[1] * sx))))
            if nw != img.shape[1]:
                img = cv2.resize(img, (nw, h_i), interpolation=cv2.INTER_AREA if sx < 1.0 else cv2.INTER_LINEAR)
        if self.augment and random.random() < 0.35:
            alpha = random.uniform(0.90, 1.10)
            beta = random.uniform(-8.0, 8.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        img_t = torch.from_numpy(1.0 - img.astype(np.float32) / 255.0).unsqueeze(0)
        ids = self.vocab.encode(r["tokens"][: self.max_len])
        return img_t, torch.tensor(ids, dtype=torch.long), r["tokens"]


class _Collate:
    def __init__(self, pad_id: int, horiz_stride: int = 8):
        self.pad_id = pad_id
        self.horiz_stride = int(horiz_stride)

    def __call__(self, batch):
        imgs, seqs, raw_toks = zip(*batch)
        max_w_raw = max(im.size(2) for im in imgs)
        hs = self.horiz_stride
        max_w = int(math.ceil(max_w_raw / float(hs)) * hs)
        B = len(imgs)
        padded_imgs = torch.zeros((B, 1, 128, max_w), dtype=torch.float32)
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


def _make_collate(pad_id: int, horiz_stride: int = 8):
    return _Collate(pad_id, horiz_stride=horiz_stride)


def _note_bag_from_tokens(toks: list[str]) -> Counter:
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
def evaluate_v2(
    model: MeasureSeqNet,
    val_ds: MeasureDataset,
    vocab: Vocab,
    device: torch.device,
    batch_size: int = 32,
    decode_limit: int = 300,
    max_len: int = 160,
    beam_size: int = 1,
) -> dict:
    model.eval()
    hs = getattr(model, "horiz_stride", 8)
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_make_collate(vocab.pad_id, hs))
    tf_ok, tf_tot = 0, 0
    for imgs, mem_pad, seqs, _raw in loader:
        imgs = imgs.to(device, non_blocking=True)
        mem_pad = mem_pad.to(device, non_blocking=True)
        seqs = seqs.to(device, non_blocking=True)
        tgt_in = seqs[:, :-1]
        tgt_out = seqs[:, 1:]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs, tgt_in, mem_pad_mask=mem_pad)
        # Skip first 3 predicted context tokens (index 0,1,2 -> CLEF, KEY, TS)
        if tgt_out.size(1) > 3:
            preds = logits[:, 3:, :].argmax(dim=-1)
            gold = tgt_out[:, 3:]
            mask = gold != vocab.pad_id
            tf_ok += int(((preds == gold) & mask).sum().item())
            tf_tot += int(mask.sum().item())
    tf_acc = tf_ok / max(tf_tot, 1)

    # Greedy or beat-conservation beam decoding note-level F1 & exact measure match
    n_dec = min(decode_limit, len(val_ds))
    rng = random.Random(42)
    idxs = list(range(len(val_ds)))
    rng.shuffle(idxs)
    idxs = idxs[:n_dec]
    sub = torch.utils.data.Subset(val_ds, idxs)
    dloader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_make_collate(vocab.pad_id, hs))

    exact_ok, total_m = 0, 0
    hit, gt_tot, hyp_tot = 0, 0, 0
    pitch_hit = 0
    samples = []
    for imgs, mem_pad, seqs, raw_toks in dloader:
        imgs = imgs.to(device)
        mem_pad = mem_pad.to(device)
        prompt = seqs[:, :4].to(device)  # [<BOS>, CLEF, KEY, TS]
        if beam_size > 1:
            ts_list = [_ts_tok_to_beats(t[3]) if len(t) > 3 else None for t in raw_toks]
            gen_cpu = model.generate_beam(
                imgs, prompt, vocab, ts_beats=ts_list, beam_size=beam_size,
                max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
            )
        else:
            gen = model.generate(imgs, prompt, max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad)
            gen_cpu = gen.cpu().tolist()
        for g_ids, gt_t in zip(gen_cpu, raw_toks):
            pred_t = vocab.decode(g_ids, stop_at_eos=True)
            total_m += 1
            if pred_t == gt_t:
                exact_ok += 1
            gb = _note_bag_from_tokens(gt_t)
            pb = _note_bag_from_tokens(pred_t)
            hit += sum((gb & pb).values())
            gt_tot += sum(gb.values())
            hyp_tot += sum(pb.values())
            gp = Counter(k[1] for k, c in gb.items() for _ in range(c))
            pp = Counter(k[1] for k, c in pb.items() for _ in range(c))
            pitch_hit += sum((gp & pp).values())
            if len(samples) < 5:
                samples.append({"gt": gt_t[:18], "pred": pred_t[:18], "exact": pred_t == gt_t})

    strict_f1 = 2.0 * hit / max(gt_tot + hyp_tot, 1)
    pitch_f1 = 2.0 * pitch_hit / max(gt_tot + hyp_tot, 1)
    return {
        "tf_tok_acc": round(tf_acc, 4),
        "beam_size": beam_size,
        "n_decoded": total_m,
        "exact_measure_acc": round(exact_ok / max(total_m, 1), 4),
        "strict_note_f1": round(strict_f1, 4),
        "pitch_only_f1": round(pitch_f1, 4),
        "notes_gt": gt_tot,
        "notes_hyp": hyp_tot,
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--horiz-stride", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--decode-limit", type=int, default=300)
    ap.add_argument("--eval-beam", type=int, default=1, help="Beam size for final unseen eval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", type=str, default="", help="Load model state_dict only and start fresh cosine schedule")
    ap.add_argument("--crop-jitter", action="store_true", help="Enable detection-margin crop jitter augmentation")
    ap.add_argument("--ckpt-out", type=str, default=str(OUT_CKPT))
    ap.add_argument("--report-out", type=str, default=str(OUT_REPORT))
    args = ap.parse_args()

    out_ckpt = Path(args.ckpt_out)
    out_report = Path(args.report_out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(DATA_ROOT / "vocab.json")
    train_ds = MeasureDataset(DATA_ROOT / "train_measures.jsonl", vocab, max_len=args.max_len, augment=True, crop_jitter=args.crop_jitter)
    val_ds = MeasureDataset(DATA_ROOT / "val_measures.jsonl", vocab, max_len=args.max_len, augment=False, crop_jitter=False)
    print(
        f"DelightOMR v2 | device={device} | vocab={len(vocab)} | horiz_stride={args.horiz_stride} | "
        f"crop_jitter={args.crop_jitter} | train={len(train_ds)} measures | val={len(val_ds)} measures",
        flush=True,
    )

    model = MeasureSeqNet(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        d_model=args.d_model,
        nhead=8,
        num_decoder_layers=args.layers,
        dim_ff=args.d_model * 4,
        dropout=0.1,
        horiz_stride=args.horiz_stride,
    ).to(device)
    if args.resume:
        ck_res = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck_res["state_dict"])
        print(f"Resumed weights (fresh optimizer/cosine LR) from: {args.resume}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=_make_collate(vocab.pad_id, args.horiz_stride),
        drop_last=False,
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
    crit = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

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
                if tgt_out.size(1) <= 3:
                    continue
                loss = crit(
                    logits[:, 3:, :].reshape(-1, len(vocab)),
                    tgt_out[:, 3:].reshape(-1),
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
        ep_sec = time.time() - et0
        rec = {"epoch": ep, "loss": round(avg_loss, 4), "lr": round(sched.get_last_lr()[0], 6), "sec": round(ep_sec, 1)}
        print(f"Epoch {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | lr={rec['lr']:.6f} | {ep_sec:.1f}s", flush=True)

        if ep % args.eval_every == 0 or ep == args.epochs:
            ev = evaluate_v2(
                model, val_ds, vocab, device,
                batch_size=args.batch_size,
                decode_limit=args.decode_limit,
                max_len=args.max_len,
                beam_size=1,
            )
            rec["val"] = {k: v for k, v in ev.items() if k != "samples"}
            print(
                f"  VAL | tf_acc={ev['tf_tok_acc']:.4f} | exact_meas={ev['exact_measure_acc']:.4f} | "
                f"strict_note_F1={ev['strict_note_f1']:.4f} | pitch_F1={ev['pitch_only_f1']:.4f} "
                f"(n={ev['n_decoded']})",
                flush=True,
            )
            if ev["strict_note_f1"] > best_f1:
                best_f1 = ev["strict_note_f1"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "vocab_size": len(vocab),
                        "pad_id": vocab.pad_id,
                        "d_model": args.d_model,
                        "layers": args.layers,
                        "horiz_stride": args.horiz_stride,
                        "epoch": ep,
                        "val": rec["val"],
                    },
                    out_ckpt,
                )
                print(f"  [BEST SAVED] -> {out_ckpt.name} (strict_note_F1={best_f1:.4f})", flush=True)
            out_report.write_text(
                json.dumps(
                    {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "params_m": round(n_params / 1e6, 2),
                        "horiz_stride": args.horiz_stride,
                        "train_measures": len(train_ds),
                        "val_measures": len(val_ds),
                        "best_strict_note_f1": best_f1,
                        "latest_samples": ev["samples"],
                        "history": history + [rec],
                        "elapsed_min": round((time.time() - t0) / 60.0, 2),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        history.append(rec)

    final_beam_ev = None
    if args.eval_beam > 1 and out_ckpt.is_file():
        ck = torch.load(out_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[FINAL BEAM EVAL] beam_size={args.eval_beam}, n={min(1000, len(val_ds))}...", flush=True)
        final_beam_ev = evaluate_v2(
            model, val_ds, vocab, device,
            batch_size=args.batch_size,
            decode_limit=1000,
            max_len=args.max_len,
            beam_size=args.eval_beam,
        )
        print(
            f"  BEAM-{args.eval_beam} | exact_meas={final_beam_ev['exact_measure_acc']:.4f} | "
            f"strict_note_F1={final_beam_ev['strict_note_f1']:.4f} | pitch_F1={final_beam_ev['pitch_only_f1']:.4f}",
            flush=True,
        )
        rep_d = json.loads(out_report.read_text(encoding="utf-8"))
        rep_d["final_beam_eval"] = {k: v for k, v in final_beam_ev.items() if k != "samples"}
        out_report.write_text(json.dumps(rep_d, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== DelightOMR v2 DONE in {(time.time() - t0) / 60.0:.2f} min | best_strict_note_F1={best_f1:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
