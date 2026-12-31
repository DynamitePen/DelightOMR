"""omr.v25_grand — DelightOMR v2.5 大谱表左右手联合 (Grand-Staff Joint RH+LH) 模型与可逆词表。

核心设计:
- 输入为纵向拼接的 (B, 1, 256, W) 双谱表条带：上方 0..127 为右手(RH)，下方 128..255 为左手(LH)，
  两行水平宽度严格对齐至相同像素 W，使 CNN 每一列特征 t 同时看见左右手同拍的音符、符干与跨谱表符杠！
- Token 序列格式 (Prompt 长度 = 5):
  [<BOS>, CLEF_R, CLEF_L, KEY:k, TS:n/d, <RH>, ...body_rh..., <LH>, ...body_lh..., <EOS>]
- 完全保留原 v2 276 个 token ID 不变，仅在末尾追加 <RH> 与 <LH>（总计 278），
  支持从 delightomr_v2_pro_robust_best.pt 1-to-1 无损热启动！
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from omr.v2_model import _ResBlock, _SinusoidalPosEnc, _voice1_dur_sum
from omr.v2_tokenizer import (
    BOS_TOK,
    EOS_TOK,
    PAD_TOK,
    Vocab,
    decode_measure,
)

RH_TOK = "<RH>"
LH_TOK = "<LH>"
GRAND_PROMPT_LEN = 5  # [<BOS>, CLEF_R, CLEF_L, KEY, TS]


def build_grand_vocab(base_vocab_path: str | Path) -> Vocab:
    base = Vocab.load(base_vocab_path)
    itos = list(base.itos)
    for tok in (RH_TOK, LH_TOK):
        if tok not in itos:
            itos.append(tok)
    return Vocab(itos)


def encode_grand_tokens(toks_rh: list[str], toks_lh: list[str]) -> list[str]:
    """Combine canonical RH and LH single-staff sequences into one joint grand-staff sequence."""
    clef_r = toks_rh[1] if len(toks_rh) > 1 else "CLEF:G"
    clef_l = toks_lh[1] if len(toks_lh) > 1 else "CLEF:F"
    key_tok = toks_rh[2] if len(toks_rh) > 2 else "KEY:0"
    ts_tok = toks_rh[3] if len(toks_rh) > 3 else "TS:4/4"

    body_rh = [t for t in toks_rh[4:] if t not in (EOS_TOK, PAD_TOK)]
    body_lh = [t for t in toks_lh[4:] if t not in (EOS_TOK, PAD_TOK)]
    return [BOS_TOK, clef_r, clef_l, key_tok, ts_tok, RH_TOK, *body_rh, LH_TOK, *body_lh, EOS_TOK]


def split_grand_tokens(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split a joint grand-staff sequence back into canonical (RH, LH) single-staff sequences."""
    clef_r = "CLEF:G"
    clef_l = "CLEF:F"
    key_tok = "KEY:0"
    ts_tok = "TS:4/4"

    body_rh: list[str] = []
    body_lh: list[str] = []
    section: str | None = None
    ctx_seen = 0

    for tok in tokens:
        if tok in (PAD_TOK, BOS_TOK):
            continue
        if tok == EOS_TOK:
            break
        if section is None:
            if tok == RH_TOK:
                section = "rh"
                continue
            if tok == LH_TOK:
                section = "lh"
                continue
            if tok.startswith("CLEF:"):
                if ctx_seen == 0:
                    clef_r = tok
                else:
                    clef_l = tok
                ctx_seen += 1
            elif tok.startswith("KEY:"):
                key_tok = tok
            elif tok.startswith("TS:"):
                ts_tok = tok
            continue
        if tok == RH_TOK:
            section = "rh"
        elif tok == LH_TOK:
            section = "lh"
        elif section == "rh":
            body_rh.append(tok)
        elif section == "lh":
            body_lh.append(tok)

    toks_rh = [BOS_TOK, clef_r, key_tok, ts_tok, *body_rh, EOS_TOK]
    toks_lh = [BOS_TOK, clef_l, key_tok, ts_tok, *body_lh, EOS_TOK]
    return toks_rh, toks_lh


def decode_grand_measure(tokens: list[str], measure_number: int = 1):
    toks_rh, toks_lh = split_grand_tokens(tokens)
    m_rh = decode_measure(toks_rh, measure_number=measure_number)
    m_lh = decode_measure(toks_lh, measure_number=measure_number)
    return m_rh, m_lh


def grand_beat_sums(tokens: list[str]) -> tuple[float, float]:
    toks_rh, toks_lh = split_grand_tokens(tokens)
    return _voice1_dur_sum(toks_rh), _voice1_dur_sum(toks_lh)


class GrandMeasureSeqNet(nn.Module):
    """Joint RH+LH grand-staff encoder-decoder (input height=256, horiz_stride=4)."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        d_model: int = 384,
        nhead: int = 8,
        num_decoder_layers: int = 6,
        dim_ff: int = 1536,
        dropout: float = 0.1,
        horiz_stride: int = 4,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.horiz_stride = int(horiz_stride)
        if self.horiz_stride not in (4, 8):
            raise ValueError(f"Unsupported horiz_stride={horiz_stride}")

        s3_w = 1 if self.horiz_stride == 4 else 2
        # H: 256 -> 128 -> 64 -> 32 -> 16 -> 8 (rows 0..3 = RH, rows 4..7 = LH)
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            _ResBlock(32, 64, stride=(2, 2)),
            _ResBlock(64, 64, stride=(1, 1)),
            _ResBlock(64, 128, stride=(2, s3_w)),
            _ResBlock(128, 128, stride=(1, 1)),
            _ResBlock(128, 256, stride=(2, 1)),
            _ResBlock(256, 256, stride=(2, 1)),
        )
        self.mem_proj = nn.Linear(256 * 8, d_model)
        self.mem_norm = nn.LayerNorm(d_model)
        self.mem_pos = _SinusoidalPosEnc(d_model, max_len=512)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.tok_pos = _SinusoidalPosEnc(d_model, max_len=512)
        self.drop = nn.Dropout(dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def warm_start_from_v2(self, v2_ckpt_path: str | Path, device: torch.device | str = "cpu") -> dict:
        """Warm-start shared CNN, decoder, embeddings & projections from v2-Pro-Robust checkpoint."""
        ck = torch.load(str(v2_ckpt_path), map_location=device, weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        own = self.state_dict()
        copied = 0
        for k, v in sd.items():
            if k in ("mem_proj.weight", "tok_emb.weight", "lm_head.weight", "lm_head.bias"):
                continue
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                copied += 1

        # mem_proj: split v2's 1024-dim single-staff projection evenly across RH (0:1024) and LH (1024:2048)
        if "mem_proj.weight" in sd and sd["mem_proj.weight"].shape == (self.d_model, 1024):
            w_v2 = sd["mem_proj.weight"]
            own["mem_proj.weight"][:, :1024].copy_(0.5 * w_v2)
            own["mem_proj.weight"][:, 1024:].copy_(0.5 * w_v2)
            copied += 1
        if "mem_proj.bias" in sd and sd["mem_proj.bias"].shape == own["mem_proj.bias"].shape:
            own["mem_proj.bias"].copy_(sd["mem_proj.bias"])
            copied += 1

        # Embeddings & lm_head: preserve exact IDs 0..old_v-1; <RH>/<LH> start freshly initialized
        old_v = int(sd["tok_emb.weight"].shape[0])
        n_copy = min(old_v, self.vocab_size)
        own["tok_emb.weight"][:n_copy].copy_(sd["tok_emb.weight"][:n_copy])
        own["lm_head.weight"][:n_copy].copy_(sd["lm_head.weight"][:n_copy])
        own["lm_head.bias"][:n_copy].copy_(sd["lm_head.bias"][:n_copy])
        copied += 3

        self.load_state_dict(own, strict=True)
        return {"copied_tensors": copied, "base_vocab_copied": n_copy, "new_vocab_size": self.vocab_size}

    def encode_image(self, imgs: torch.Tensor) -> torch.Tensor:
        feat = self.enc(imgs)  # (B, 256, 8, T)
        B, C, H, T = feat.shape
        seq = feat.permute(0, 3, 1, 2).reshape(B, T, C * H)
        mem = self.mem_norm(self.mem_proj(seq))
        return self.mem_pos(mem)

    def forward(
        self,
        imgs: torch.Tensor,
        tgt_in: torch.Tensor,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mem = self.encode_image(imgs)
        L = tgt_in.size(1)
        x = self.drop(self.tok_pos(self.tok_emb(tgt_in) * math.sqrt(self.d_model)))
        causal = torch.triu(torch.ones((L, L), device=imgs.device, dtype=torch.bool), diagonal=1)
        tgt_pad = (tgt_in == self.pad_id)
        out = self.decoder(
            tgt=x,
            memory=mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=mem_pad_mask,
        )
        return self.lm_head(self.out_norm(out))

    @torch.no_grad()
    def generate(
        self,
        imgs: torch.Tensor,
        prompt_ids: torch.Tensor,
        max_len: int = 240,
        eos_id: int = 2,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.eval()
        B = imgs.size(0)
        mem = self.encode_image(imgs)
        cur = prompt_ids.clone()
        finished = torch.zeros(B, dtype=torch.bool, device=imgs.device)
        for _ in range(max_len - cur.size(1)):
            L = cur.size(1)
            x = self.tok_pos(self.tok_emb(cur) * math.sqrt(self.d_model))
            causal = torch.triu(torch.ones((L, L), device=imgs.device, dtype=torch.bool), diagonal=1)
            out = self.decoder(
                tgt=x,
                memory=mem,
                tgt_mask=causal,
                memory_key_padding_mask=mem_pad_mask,
            )
            logits = self.lm_head(self.out_norm(out[:, -1, :]))
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if finished.all():
                break
        return cur

    @torch.no_grad()
    def generate_beam_grand(
        self,
        imgs: torch.Tensor,
        prompt_ids: torch.Tensor,
        vocab: Vocab,
        ts_beats: list[float] | None = None,
        beam_size: int = 3,
        max_len: int = 240,
        eos_id: int = 2,
        mem_pad_mask: torch.Tensor | None = None,
        beat_bonus: tuple[float, float, float] = (1.2, 1.2, 0.6),
    ) -> list[list[int]]:
        """Dual-hand beam search with joint RH+LH beat-conservation bonus."""
        if beam_size <= 1:
            return self.generate(imgs, prompt_ids, max_len=max_len, eos_id=eos_id, mem_pad_mask=mem_pad_mask).cpu().tolist()
        self.eval()
        mem_all = self.encode_image(imgs)
        B = imgs.size(0)
        b_rh, b_lh, b_both = beat_bonus
        results: list[list[int]] = []

        for bi in range(B):
            mem = mem_all[bi : bi + 1].expand(beam_size, -1, -1)
            mpad = mem_pad_mask[bi : bi + 1].expand(beam_size, -1) if mem_pad_mask is not None else None
            p0 = prompt_ids[bi].tolist()
            active: list[tuple[list[int], float]] = [(p0, 0.0)]
            done: list[tuple[list[int], float]] = []

            for _ in range(max_len - len(p0)):
                if not active:
                    break
                k_cur = len(active)
                seq_t = torch.tensor([b[0] for b in active], dtype=torch.long, device=imgs.device)
                L = seq_t.size(1)
                x = self.tok_pos(self.tok_emb(seq_t) * math.sqrt(self.d_model))
                causal = torch.triu(torch.ones((L, L), device=imgs.device, dtype=torch.bool), diagonal=1)
                out = self.decoder(
                    tgt=x,
                    memory=mem[:k_cur],
                    tgt_mask=causal,
                    memory_key_padding_mask=mpad[:k_cur] if mpad is not None else None,
                )
                lprobs = torch.log_softmax(self.lm_head(self.out_norm(out[:, -1, :])), dim=-1)
                cand_active: list[tuple[list[int], float]] = []
                for idx_b, (seq_b, lp_b) in enumerate(active):
                    top_lp, top_id = torch.topk(lprobs[idx_b], k=min(beam_size, self.vocab_size))
                    for lp_step, tid in zip(top_lp.tolist(), top_id.tolist()):
                        nxt_seq = seq_b + [tid]
                        nxt_lp = lp_b + lp_step
                        if tid == eos_id:
                            done.append((nxt_seq, nxt_lp))
                        else:
                            cand_active.append((nxt_seq, nxt_lp))
                cand_active.sort(key=lambda t: t[1], reverse=True)
                active = cand_active[:beam_size]
                if len(done) >= beam_size and active:
                    worst_done = sorted(done, key=lambda t: t[1], reverse=True)[beam_size - 1][1]
                    if active[0][1] < worst_done:
                        break

            pool = done if done else active
            target_beats = ts_beats[bi] if ts_beats is not None and bi < len(ts_beats) else None
            best_seq = pool[0][0]
            best_score = -1e18
            for seq_b, lp_b in pool:
                norm_len = max(1, len(seq_b) - len(p0))
                score = lp_b / (norm_len ** 0.25)
                if target_beats is not None and target_beats > 0:
                    toks_b = vocab.decode(seq_b, stop_at_eos=True)
                    d_rh, d_lh = grand_beat_sums(toks_b)
                    ok_rh = abs(d_rh - target_beats) <= 0.015
                    ok_lh = abs(d_lh - target_beats) <= 0.015
                    if ok_rh:
                        score += b_rh
                    if ok_lh:
                        score += b_lh
                    if ok_rh and ok_lh:
                        score += b_both
                if score > best_score:
                    best_score = score
                    best_seq = seq_b
            results.append(best_seq)
        return results
