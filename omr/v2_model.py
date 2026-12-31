"""omr.v2_model — DelightOMR v2/v2-Pro 端到端单小节视觉序列模型。

特性:
- 支持 horiz_stride=8 (MVP 7.43M 向后兼容) 与 horiz_stride=4 (v2-Pro 高水平分辨率，精准区分符杠/符尾/三连音/附点!);
- 垂直方向 128 -> 4 行保留音高空间几何，拼成 (B, W/horiz_stride, 4*256) 投影至 d_model;
- 多层 TransformerDecoder (causal + padding mask, norm_first=True);
- 支持 prompt=[<BOS>, CLEF:*, KEY:*, TS:*] 批量贪心解码 generate() 与带拍数守恒奖励的 generate_beam()。
"""
from __future__ import annotations

import math
from fractions import Fraction

import torch
import torch.nn as nn


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != (1, 1) or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.short(x))


class _SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


def _voice1_dur_sum(toks: list[str], v1_tok: str = "<V1>", v2_tok: str = "<V2>", eos_tok: str = "<EOS>") -> float:
    total = Fraction(0, 1)
    in_v1 = False
    for t in toks:
        if t == v1_tok:
            in_v1 = True
            continue
        if t == v2_tok or t == eos_tok:
            if in_v1:
                break
            continue
        if in_v1 and t.startswith("D:"):
            body = t[2:]
            try:
                if "/" in body:
                    a, b = body.split("/", 1)
                    total += Fraction(int(a), int(b))
                else:
                    total += Fraction(int(body), 1)
            except Exception:
                pass
    return float(total)


class MeasureSeqNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 4,
        dim_ff: int = 1024,
        dropout: float = 0.1,
        horiz_stride: int = 8,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.horiz_stride = int(horiz_stride)
        if self.horiz_stride not in (4, 8):
            raise ValueError(f"Unsupported horiz_stride={horiz_stride}, expected 4 or 8")

        s3_w = 1 if self.horiz_stride == 4 else 2
        # H: 128 -> 64 -> 32 -> 16 -> 8 -> 4; W: W -> W/2 -> W/4 -> W/(4 or 8)
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 2), padding=1, bias=False),  # 64, W/2
            nn.BatchNorm2d(32),
            nn.GELU(),
            _ResBlock(32, 64, stride=(2, 2)),     # 32, W/4
            _ResBlock(64, 64, stride=(1, 1)),
            _ResBlock(64, 128, stride=(2, s3_w)), # 16, W/4 or W/8
            _ResBlock(128, 128, stride=(1, 1)),
            _ResBlock(128, 256, stride=(2, 1)),   # 8, W/4 or W/8
            _ResBlock(256, 256, stride=(2, 1)),   # 4, W/4 or W/8
        )
        self.mem_proj = nn.Linear(256 * 4, d_model)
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

    def encode_image(self, imgs: torch.Tensor) -> torch.Tensor:
        feat = self.enc(imgs)  # (B, 256, 4, T)
        B, C, H, T = feat.shape
        seq = feat.permute(0, 3, 1, 2).reshape(B, T, C * H)
        mem = self.mem_norm(self.mem_proj(seq))
        return self.mem_pos(mem)

    def forward(self, imgs: torch.Tensor, tgt_in: torch.Tensor, mem_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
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
        max_len: int = 192,
        eos_id: int = 2,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched greedy decoding starting from prompt_ids (B, P)."""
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
    def generate_beam(
        self,
        imgs: torch.Tensor,
        prompt_ids: torch.Tensor,
        vocab,
        ts_beats: list[float] | None = None,
        beam_size: int = 3,
        max_len: int = 192,
        eos_id: int = 2,
        beat_bonus: float = 1.5,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Per-sample beam search with optional hard beat-conservation bonus (+1.5 log-prob)."""
        if beam_size <= 1:
            return self.generate(imgs, prompt_ids, max_len=max_len, eos_id=eos_id, mem_pad_mask=mem_pad_mask).cpu().tolist()
        self.eval()
        mem_all = self.encode_image(imgs)
        B = imgs.size(0)
        results: list[list[int]] = []

        for bi in range(B):
            mem = mem_all[bi : bi + 1].expand(beam_size, -1, -1)
            mpad = mem_pad_mask[bi : bi + 1].expand(beam_size, -1) if mem_pad_mask is not None else None
            p0 = prompt_ids[bi].tolist()
            # Separate active (always identical length!) and done (finished with EOS)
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
                    dur_sum = _voice1_dur_sum(toks_b)
                    if abs(dur_sum - target_beats) <= 0.015:
                        score += beat_bonus
                if score > best_score:
                    best_score = score
                    best_seq = seq_b
            results.append(best_seq)
        return results
