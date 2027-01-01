"""train_v3_next2d.py — 训练 DelightOMR v3-NeXt2D (IJCV 2026 SMT++ 四大升级)。

核心特性:
1. ConvNeXt-3stage (`[64,128,256]`, depths `[3,3,9]`, 5.54M) 热启动自 MIT 许可 `PRAIG/smt-fp-grandstaff/model.safetensors`;
   严格对齐输入极性 `gray / 255.0` (白底=1.0，黑墨=0.0，右侧白边填充 `1.0` 至 16 的倍数)。
2. 保留 2D 空间网格 `(H_e=16, W_e=W//16)` + 2D 正弦位置编码 + `make_2d_mem_pad_mask`。
3. 无损纵向时间对齐 (Beat-Interleaved) 大谱表 Token 序列 (`<SLICE>/<R1>/<R2>/<L1>/<L2>`, vocab=283)。
4. 20% Noisy Teacher Forcing (`--noisy-tf 0.20`): 仅对解码器输入正文位 (`pos >= V3_PROMPT_LEN`)
   随机替换非 PAD/BOS/EOS token，抑制自回归 LM 前缀过拟合与幻觉！
5. 在线多字体/退化增强 (`crop_jitter`, ink erode/dilate, blur, contrast/brightness, light noise)。
6. 差分学习率 (`0.5*lr` ConvNeXt encoder, `1.0*lr` decoder)，500-step warmup + cosine decay，
   每 `--eval-every` 轮双验证 `val_v3_leipzig` + `val_v3_multifont`，按 `avg_joint_f1` 保存最佳权重！
"""
from __future__ import annotations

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

from omr.paths import DATA_ROOT as OMR_DATA_ROOT  # noqa: E402
from omr.v2_tokenizer import Vocab, decode_measure, quantize_ql  # noqa: E402
from omr.v3_next2d import (  # noqa: E402
    GrandNext2DNet,
    V3_PROMPT_LEN,
    make_2d_mem_pad_mask,
    v3_beat_sums,
    v3_interleaved_to_single_staff,
)

DATA_ROOT = OMR_DATA_ROOT / "delightomr_v3_next2d"
DEFAULT_SMT_WEIGHTS = OMR_DATA_ROOT / "smt_weights" / "PRAIG__smt-fp-grandstaff" / "model.safetensors"
OUT_CKPT = ROOT / "data" / "runs" / "delightomr_v3_next2d_best.pt"
OUT_REPORT = DATA_ROOT / "v3_eval_report.json"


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


def _apply_noisy_tf(
    tgt_in: torch.Tensor,
    prompt_len: int,
    noise_prob: float,
    vocab_size: int,
    special_ids: tuple[int, ...],
) -> torch.Tensor:
    """Corrupt `noise_prob` fraction of decoder body inputs (pos >= prompt_len), leaving ground-truth labels clean."""
    if noise_prob <= 0.0 or tgt_in.size(1) <= prompt_len:
        return tgt_in
    noisy = tgt_in.clone()
    body = noisy[:, prompt_len:]
    valid = torch.ones_like(body, dtype=torch.bool)
    for sid in special_ids:
        valid &= body != int(sid)
    drop_mask = (torch.rand(body.shape, device=body.device) < noise_prob) & valid
    if not drop_mask.any():
        return noisy
    lo = 4  # skip <PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3
    rand_toks = torch.randint(lo, vocab_size, body.shape, device=body.device, dtype=body.dtype)
    body[drop_mask] = rand_toks[drop_mask]
    return noisy


class V3GrandDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        vocab: Vocab,
        max_len: int = 280,
        max_w: int = 768,
        augment: bool = False,
        crop_jitter: bool = False,
    ):
        recs = []
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            recs.append(r)
        self.recs = recs
        self.vocab = vocab
        self.max_len = int(max_len)
        self.max_w = int(max_w)
        self.augment = bool(augment)
        self.crop_jitter = bool(crop_jitter)
        self._morph_kernel = np.ones((2, 2), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        im_r = _read_gray(r["img_rh"])
        im_l = _read_gray(r["img_lh"])
        w_target = min(self.max_w, max(im_r.shape[1], im_l.shape[1], 24))
        if im_r.shape[1] != w_target:
            im_r = cv2.resize(im_r, (w_target, 128), interpolation=cv2.INTER_AREA if im_r.shape[1] > w_target else cv2.INTER_LINEAR)
        if im_l.shape[1] != w_target:
            im_l = cv2.resize(im_l, (w_target, 128), interpolation=cv2.INTER_AREA if im_l.shape[1] > w_target else cv2.INTER_LINEAR)

        if self.crop_jitter and random.random() < 0.65:
            im_r = _vshift(im_r, random.randint(-5, 5))
            im_l = _vshift(im_l, random.randint(-5, 5))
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

        img = np.vstack([im_r, im_l])  # (256, W) uint8
        if self.augment:
            # Ink erode/dilate (bold/thin strokes)
            if random.random() < 0.25:
                if random.random() < 0.5:
                    img = cv2.erode(img, self._morph_kernel, iterations=1)
                else:
                    img = cv2.dilate(img, self._morph_kernel, iterations=1)
            # Mild Gaussian blur
            if random.random() < 0.15:
                sigma = random.uniform(0.3, 0.8)
                img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)
            # Contrast / brightness
            if random.random() < 0.35:
                alpha = random.uniform(0.88, 1.12)
                beta = random.uniform(-10.0, 10.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            # Light background noise
            if random.random() < 0.20:
                sigma_n = random.uniform(1.5, 5.0)
                noise = np.random.normal(0.0, sigma_n, img.shape).astype(np.float32)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # SMT polarity: white background = 1.0, dark ink = 0.0
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        ids = self.vocab.encode(r["tokens"][: self.max_len])
        return img_t, torch.tensor(ids, dtype=torch.long), r["tokens"]


class _V3Collate:
    def __init__(self, pad_id: int, stride: int = 16):
        self.pad_id = int(pad_id)
        self.stride = int(stride)

    def __call__(self, batch):
        imgs, seqs, raw_toks = zip(*batch)
        max_w_raw = max(im.size(2) for im in imgs)
        st = self.stride
        max_w = int(math.ceil(max_w_raw / float(st)) * st)
        B = len(imgs)
        # Right-pad with white = 1.0 to match SMT ConvNeXt polarity
        padded_imgs = torch.ones((B, 1, 256, max_w), dtype=torch.float32)
        valid_widths: list[int] = []
        for i, im in enumerate(imgs):
            w = im.size(2)
            padded_imgs[i, :, :, :w] = im
            valid_widths.append(w)

        h_e = 256 // st
        w_e = max_w // st
        mem_pad = make_2d_mem_pad_mask(valid_widths, h_e=h_e, w_e=w_e, stride=st)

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
    for s in (list(m.voices) if m.voices else [m])[:2]:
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
def evaluate_v3(
    model: GrandNext2DNet,
    val_ds: V3GrandDataset,
    vocab: Vocab,
    device: torch.device,
    batch_size: int = 16,
    decode_limit: int = 250,
    max_len: int = 280,
) -> dict:
    model.eval()
    skip_ctx = 0  # R-结构: 让模型自预测谱首(谱号/调号/拍号),端到端化
    loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=_V3Collate(vocab.pad_id, model.horiz_stride),
    )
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
    dloader = DataLoader(
        sub, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=_V3Collate(vocab.pad_id, model.horiz_stride),
    )

    exact_ok, total_m, both_beat_ok = 0, 0, 0
    rh_hit = rh_gt = rh_hyp = 0
    lh_hit = lh_gt = lh_hyp = 0
    for imgs, mem_pad, seqs, raw_toks in dloader:
        imgs = imgs.to(device)
        mem_pad = mem_pad.to(device)
        prompt = seqs[:, :1].to(device)  # R-结构: 只给 <BOS>,谱首由模型生成
        ts_list = [_ts_tok_to_beats(t[4]) if len(t) > 4 else None for t in raw_toks]
        gen_cpu = model.generate(
            imgs, prompt, max_len=max_len, eos_id=vocab.eos_id, mem_pad_mask=mem_pad,
        ).cpu().tolist()
        for g_ids, gt_t, tb in zip(gen_cpu, raw_toks, ts_list):
            pred_t = vocab.decode(g_ids, stop_at_eos=True)
            total_m += 1
            if pred_t == gt_t:
                exact_ok += 1
            gt_rh, gt_lh = v3_interleaved_to_single_staff(gt_t)
            pr_rh, pr_lh = v3_interleaved_to_single_staff(pred_t)
            grb, prb = _note_bag_single(gt_rh), _note_bag_single(pr_rh)
            glb, plb = _note_bag_single(gt_lh), _note_bag_single(pr_lh)
            rh_hit += sum((grb & prb).values()); rh_gt += sum(grb.values()); rh_hyp += sum(prb.values())
            lh_hit += sum((glb & plb).values()); lh_gt += sum(glb.values()); lh_hyp += sum(plb.values())
            if tb is not None and tb > 0:
                dr, dl = v3_beat_sums(pred_t)
                if abs(dr - tb) <= 0.015 and abs(dl - tb) <= 0.015:
                    both_beat_ok += 1

    rh_f1 = 2.0 * rh_hit / max(rh_gt + rh_hyp, 1)
    lh_f1 = 2.0 * lh_hit / max(lh_gt + lh_hyp, 1)
    joint_f1 = 2.0 * (rh_hit + lh_hit) / max(rh_gt + rh_hyp + lh_gt + lh_hyp, 1)
    return {
        "tf_tok_acc": round(tf_acc, 4),
        "n_decoded": total_m,
        "exact_grand_acc": round(exact_ok / max(total_m, 1), 4),
        "rh_strict_f1": round(rh_f1, 4),
        "lh_strict_f1": round(lh_f1, 4),
        "joint_strict_f1": round(joint_f1, 4),
        "both_beat_ok_rate": round(both_beat_ok / max(total_m, 1), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--encoder-lr-mult", type=float, default=0.5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--noisy-tf", type=float, default=0.20)
    ap.add_argument("--label-smoothing", type=float, default=0.03)
    ap.add_argument("--data-root", type=str, default=str(DATA_ROOT))
    ap.add_argument("--smt-weights", type=str, default=str(DEFAULT_SMT_WEIGHTS))
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--max-len", type=int, default=280)
    ap.add_argument("--max-w", type=int, default=768)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--decode-limit", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crop-jitter", action="store_true")
    ap.add_argument("--ckpt-out", type=str, default=str(OUT_CKPT))
    ap.add_argument("--report-out", type=str, default=str(OUT_REPORT))
    args = ap.parse_args()

    data_root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(data_root / "vocab.json")
    train_ds = V3GrandDataset(data_root / "train_v3.jsonl", vocab, max_len=args.max_len, max_w=args.max_w, augment=True, crop_jitter=args.crop_jitter)
    val_l_ds = V3GrandDataset(data_root / "val_v3_leipzig.jsonl", vocab, max_len=args.max_len, max_w=args.max_w, augment=False, crop_jitter=False)
    val_m_path = data_root / "val_v3_multifont.jsonl"
    val_m_ds = V3GrandDataset(val_m_path, vocab, max_len=args.max_len, max_w=args.max_w, augment=False, crop_jitter=False) if val_m_path.is_file() else None

    print(
        f"DelightOMR v3-NeXt2D | device={device} | data={data_root} | vocab={len(vocab)} | "
        f"train={len(train_ds)} | val_leipzig={len(val_l_ds)} | "
        f"val_multifont={len(val_m_ds) if val_m_ds else 0} | noisy_tf={args.noisy_tf} | "
        f"crop_jitter={args.crop_jitter}",
        flush=True,
    )

    model = GrandNext2DNet(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        d_model=args.d_model,
        nhead=8,
        num_decoder_layers=args.layers,
        dim_ff=args.d_model * 4,
        dropout=0.1,
        max_h_feat=32,
        max_w_feat=max(64, math.ceil(args.max_w / 16.0) + 4),
        max_seq_len=max(512, args.max_len + 16),
    ).to(device)

    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck_r["state_dict"], strict=True)
        print(f"Resumed v3 checkpoint: {args.resume} (prev={ck_r.get('val_metrics')})", flush=True)
    elif args.smt_weights and Path(args.smt_weights).is_file():
        ws_info = model.load_convnext_from_smt(args.smt_weights)
        print(f"Warm-started ConvNeXt encoder from SMT: {ws_info}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params / 1e6:.2f}M", flush=True)

    enc_ids = {id(p) for p in model.encoder.parameters()}
    enc_params = [p for p in model.parameters() if id(p) in enc_ids]
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr * float(args.encoder_lr_mult)},
            {"params": dec_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
        collate_fn=_V3Collate(vocab.pad_id, model.horiz_stride),
    )

    ga = max(1, int(args.grad_accum))
    steps_per_ep = max(1, math.ceil(len(train_loader) / float(ga)))
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, min(int(args.warmup_steps), total_steps // 2))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    crit = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=float(args.label_smoothing))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    skip_ctx = 0  # R-结构: 训练损失覆盖谱首预测
    special_ids = (vocab.pad_id, vocab.bos_id, vocab.eos_id, vocab.unk_id)

    out_ckpt = Path(args.ckpt_out)
    out_report = Path(args.report_out)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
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
            if tgt_out.size(1) <= skip_ctx:
                continue
            tgt_in_noisy = _apply_noisy_tf(
                tgt_in, prompt_len=V3_PROMPT_LEN, noise_prob=float(args.noisy_tf),
                vocab_size=len(vocab), special_ids=special_ids,
            )
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs, tgt_in_noisy, mem_pad_mask=mem_pad)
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
            "lr_enc": round(float(opt.param_groups[0]["lr"]), 6),
            "lr_dec": round(float(opt.param_groups[1]["lr"]), 6),
            "ep_sec": round(time.time() - et0, 1),
        }
        if ep % args.eval_every == 0 or ep == args.epochs:
            ev_l = evaluate_v3(
                model, val_l_ds, vocab, device,
                batch_size=args.batch_size, decode_limit=args.decode_limit, max_len=args.max_len,
            )
            if val_m_ds is not None and len(val_m_ds) > 0:
                ev_m = evaluate_v3(
                    model, val_m_ds, vocab, device,
                    batch_size=args.batch_size, decode_limit=args.decode_limit, max_len=args.max_len,
                )
                avg_j = round(0.5 * (ev_l["joint_strict_f1"] + ev_m["joint_strict_f1"]), 4)
            else:
                ev_m = None
                avg_j = ev_l["joint_strict_f1"]

            rec["val_leipzig"] = ev_l
            rec["val_multifont"] = ev_m
            rec["avg_joint_f1"] = avg_j

            mf_str = (
                f" | MF_J={ev_m['joint_strict_f1']:.4f} exact={ev_m['exact_grand_acc']:.4f} beat={ev_m['both_beat_ok_rate']:.4f}"
                if ev_m else ""
            )
            print(
                f"EP {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | "
                f"LPZ_J={ev_l['joint_strict_f1']:.4f} (RH={ev_l['rh_strict_f1']:.4f} LH={ev_l['lh_strict_f1']:.4f} "
                f"exact={ev_l['exact_grand_acc']:.4f} beat={ev_l['both_beat_ok_rate']:.4f})"
                f"{mf_str} | AVG={avg_j:.4f} | {rec['ep_sec']:.1f}s",
                flush=True,
            )
            if avg_j > best_score:
                best_score = avg_j
                torch.save(
                    {
                        "arch": "v3_next2d",
                        "input_polarity": "white_one",
                        "state_dict": model.state_dict(),
                        "vocab_size": len(vocab),
                        "vocab_path": str(data_root / "vocab.json"),
                        "pad_id": vocab.pad_id,
                        "d_model": args.d_model,
                        "layers": args.layers,
                        "horiz_stride": 16,
                        "vert_stride": 16,
                        "max_h_feat": model.pos2d.max_h,
                        "max_w_feat": model.pos2d.max_w,
                        "max_seq_len": max(512, args.max_len + 16),
                        "epoch": ep,
                        "val_metrics": {"leipzig": ev_l, "multifont": ev_m, "avg_joint_f1": avg_j},
                    },
                    str(out_ckpt),
                )
                print(f"  -> Saved BEST v3-NeXt2D ckpt: {out_ckpt} (avg_joint_f1={best_score:.4f})", flush=True)
        else:
            print(
                f"EP {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | lr_enc={rec['lr_enc']:.6f} lr_dec={rec['lr_dec']:.6f} | {rec['ep_sec']:.1f}s",
                flush=True,
            )
        history.append(rec)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arch": "v3_next2d",
        "params_M": round(n_params / 1e6, 2),
        "best_avg_joint_f1": best_score,
        "noisy_tf": args.noisy_tf,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {out_report}", flush=True)


if __name__ == "__main__":
    main()
