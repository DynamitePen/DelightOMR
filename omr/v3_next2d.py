"""omr.v3_next2d — DelightOMR v3-NeXt2D 大谱表联合视觉序列模型 (IJCV 2026 SMT++ 四大升级)。

实现 IJCV 2026 SMT++ 论文验证的全部四项核心升级:
1. ConvNeXt-3stage 视觉编码器 (`hidden_sizes=[64,128,256], depths=[3,3,9]`, 5.54M)，
   支持从 MIT 许可 `PRAIG/smt-fp-grandstaff/model.safetensors` 1-to-1 无损热启动；
   输入极性严格对齐 SMT: `gray / 255.0` (白底=1.0，黑墨=0.0，白边填充=1.0)。
2. 保留 2D 空间特征网格 `(H_e=16, W_e=W//16)` 不压扁垂直高度，并叠加 2D 正弦位置编码
   (IJCV 2026 Eq. 2: 前 `d_model//2` 通道编码 x/列，后 `d_model//2` 通道编码 y/行)。
3. 无损纵向时间对齐 (Beat-Interleaved) 大谱表 Token 化:
   `[<BOS>, CLEF_R, CLEF_L, KEY:k, TS:n/d, <SLICE>, (<R1>..)(<R2>..)(<L1>..)(<L2>..), ..., <EOS>]`
   在原有 278 词表末尾仅追加 5 个结构 token (`<SLICE>`, `<R1>`, `<R2>`, `<L1>`, `<L2>` -> 283)，
   完全无损可逆往返 v2.5 规范 token 与 music21 Measure。
4. 配合训练脚本启用 20% Noisy Teacher Forcing 与 8 字体 SMuFL 增强。
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn as nn
from transformers import ConvNextConfig, ConvNextModel

from omr.v2_model import _SinusoidalPosEnc, _voice1_dur_sum
from omr.v2_tokenizer import (
    ACCENT_TOK,
    BOS_TOK,
    CHORD_TOK,
    EOS_TOK,
    FERMATA_TOK,
    GRACE_TOK,
    PAD_TOK,
    REST_TOK,
    STACC_TOK,
    TENUTO_TOK,
    TIE_C_TOK,
    TIE_E_TOK,
    TIE_S_TOK,
    V1_TOK,
    V2_TOK,
    Vocab,
    decode_measure,
    parse_dur,
)
from omr.v25_grand import split_grand_tokens

SLICE_TOK = "<SLICE>"
R1_TOK = "<R1>"
R2_TOK = "<R2>"
L1_TOK = "<L1>"
L2_TOK = "<L2>"
V3_NEW_TOKENS = (SLICE_TOK, R1_TOK, R2_TOK, L1_TOK, L2_TOK)
V3_LANE_ORDER = (R1_TOK, R2_TOK, L1_TOK, L2_TOK)
V3_PROMPT_LEN = 5  # [<BOS>, CLEF_R, CLEF_L, KEY, TS]

_MODIFIER_TOKS = {
    TIE_S_TOK, TIE_C_TOK, TIE_E_TOK,
    STACC_TOK, ACCENT_TOK, TENUTO_TOK, FERMATA_TOK,
}


def build_v3_vocab(base_vocab_path: str | Path) -> Vocab:
    """Extend a v2.5 grand vocab (278) with 5 beat-interleaving structural tokens (283)."""
    base = Vocab.load(base_vocab_path)
    itos = list(base.itos)
    for tok in V3_NEW_TOKENS:
        if tok not in itos:
            itos.append(tok)
    return Vocab(itos)


def _split_voices_body(single_toks: list[str]) -> tuple[list[str], list[str]]:
    """Split a canonical single-staff token sequence into raw (v1_toks, v2_toks) bodies."""
    v1: list[str] = []
    v2: list[str] = []
    cur = 0
    for tok in single_toks:
        if tok in (PAD_TOK, BOS_TOK):
            continue
        if tok == EOS_TOK:
            break
        if tok.startswith(("CLEF:", "KEY:", "TS:")):
            continue
        if tok == V1_TOK:
            cur = 1
        elif tok == V2_TOK:
            cur = 2
        else:
            if cur == 0:
                cur = 1
            if cur == 1:
                v1.append(tok)
            else:
                v2.append(tok)
    return v1, v2


def _parse_voice_events(vtoks: list[str]) -> list[tuple[Fraction, int, list[str]]]:
    """Parse one voice token stream into lossless `(onset_frac, order_idx, event_toks)` tuples."""
    events: list[tuple[Fraction, int, list[str]]] = []
    i = 0
    n = len(vtoks)
    off = Fraction(0, 1)
    order = 0

    while i < n:
        t = vtoks[i]
        if t == REST_TOK:
            ev = [REST_TOK]
            i += 1
            dur_fr = Fraction(1, 1)
            if i < n and vtoks[i].startswith("D:"):
                ev.append(vtoks[i])
                try:
                    dur_fr = parse_dur(vtoks[i])
                except Exception:
                    pass
                i += 1
            events.append((off, order, ev))
            order += 1
            off += dur_fr
            continue

        is_grace = False
        ev: list[str] = []
        if t == GRACE_TOK:
            is_grace = True
            ev.append(GRACE_TOK)
            i += 1
            if i >= n:
                events.append((off, order, ev))
                order += 1
                break
            t = vtoks[i]

        if not t.startswith("P:"):
            # Preserve any unexpected token verbatim so round-trip stays lossless.
            events.append((off, order, [t]))
            order += 1
            i += 1
            continue

        while i < n and vtoks[i].startswith("P:"):
            ev.append(vtoks[i])
            i += 1
            if i < n and vtoks[i] == CHORD_TOK:
                ev.append(CHORD_TOK)
                i += 1
                continue
            break

        dur_fr = Fraction(0, 1) if is_grace else Fraction(1, 1)
        if not is_grace and i < n and vtoks[i].startswith("D:"):
            ev.append(vtoks[i])
            try:
                dur_fr = parse_dur(vtoks[i])
            except Exception:
                pass
            i += 1

        while i < n and vtoks[i] in _MODIFIER_TOKS:
            ev.append(vtoks[i])
            i += 1

        events.append((off, order, ev))
        order += 1
        if not is_grace:
            off += dur_fr

    return events


def v25_tokens_to_v3_interleaved(v25_tokens: list[str]) -> list[str]:
    """Convert canonical v2.5 `<RH>...<LH>...` tokens to lossless onset-interleaved v3 tokens."""
    toks_rh, toks_lh = split_grand_tokens(v25_tokens)
    clef_r = toks_rh[1] if len(toks_rh) > 1 else "CLEF:G"
    clef_l = toks_lh[1] if len(toks_lh) > 1 else "CLEF:F"
    key_tok = toks_rh[2] if len(toks_rh) > 2 else "KEY:0"
    ts_tok = toks_rh[3] if len(toks_rh) > 3 else "TS:4/4"

    r1_raw, r2_raw = _split_voices_body(toks_rh)
    l1_raw, l2_raw = _split_voices_body(toks_lh)

    lane_events = {
        R1_TOK: _parse_voice_events(r1_raw),
        R2_TOK: _parse_voice_events(r2_raw),
        L1_TOK: _parse_voice_events(l1_raw),
        L2_TOK: _parse_voice_events(l2_raw),
    }

    by_onset: dict[Fraction, dict[str, list[tuple[int, list[str]]]]] = {}
    for lane_tok in V3_LANE_ORDER:
        for onset, order, ev in lane_events[lane_tok]:
            by_onset.setdefault(onset, {}).setdefault(lane_tok, []).append((order, ev))

    out = [BOS_TOK, clef_r, clef_l, key_tok, ts_tok]
    for onset in sorted(by_onset.keys()):
        out.append(SLICE_TOK)
        lanes = by_onset[onset]
        for lane_tok in V3_LANE_ORDER:
            evs = lanes.get(lane_tok)
            if not evs:
                continue
            out.append(lane_tok)
            evs.sort(key=lambda x: x[0])
            for _ord, ev in evs:
                out.extend(ev)
    out.append(EOS_TOK)
    return out


def v3_interleaved_to_single_staff(v3_tokens: list[str]) -> tuple[list[str], list[str]]:
    """Decode onset-interleaved v3 tokens back into canonical `(toks_rh, toks_lh)` single-staff lists."""
    # Fallback cleanly if caller accidentally passes legacy v2.5 <RH>/<LH> tokens.
    if not any(t in V3_NEW_TOKENS for t in v3_tokens):
        return split_grand_tokens(v3_tokens)

    clef_r = "CLEF:G"
    clef_l = "CLEF:F"
    key_tok = "KEY:0"
    ts_tok = "TS:4/4"
    ctx_seen = 0
    in_body = False
    cur_lane: str | None = None
    lanes: dict[str, list[str]] = {R1_TOK: [], R2_TOK: [], L1_TOK: [], L2_TOK: []}

    for tok in v3_tokens:
        if tok in (PAD_TOK, BOS_TOK):
            continue
        if tok == EOS_TOK:
            break
        if tok == SLICE_TOK:
            in_body = True
            cur_lane = None
            continue
        if tok in lanes:
            in_body = True
            cur_lane = tok
            continue
        if not in_body:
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
        if cur_lane is None:
            cur_lane = R1_TOK
        lanes[cur_lane].append(tok)

    toks_rh = [BOS_TOK, clef_r, key_tok, ts_tok]
    if lanes[R1_TOK]:
        toks_rh.append(V1_TOK)
        toks_rh.extend(lanes[R1_TOK])
    if lanes[R2_TOK]:
        toks_rh.append(V2_TOK)
        toks_rh.extend(lanes[R2_TOK])
    toks_rh.append(EOS_TOK)

    toks_lh = [BOS_TOK, clef_l, key_tok, ts_tok]
    if lanes[L1_TOK]:
        toks_lh.append(V1_TOK)
        toks_lh.extend(lanes[L1_TOK])
    if lanes[L2_TOK]:
        toks_lh.append(V2_TOK)
        toks_lh.extend(lanes[L2_TOK])
    toks_lh.append(EOS_TOK)
    return toks_rh, toks_lh


def v3_interleaved_to_v25_tokens(v3_tokens: list[str]) -> list[str]:
    """Convert onset-interleaved v3 tokens back to canonical v2.5 `<RH>...<LH>...` tokens."""
    from omr.v25_grand import encode_grand_tokens

    toks_rh, toks_lh = v3_interleaved_to_single_staff(v3_tokens)
    return encode_grand_tokens(toks_rh, toks_lh)


def decode_v3_measure(tokens: list[str], measure_number: int = 1):
    toks_rh, toks_lh = v3_interleaved_to_single_staff(tokens)
    return decode_measure(toks_rh, measure_number=measure_number), decode_measure(toks_lh, measure_number=measure_number)


def v3_beat_sums(tokens: list[str]) -> tuple[float, float]:
    toks_rh, toks_lh = v3_interleaved_to_single_staff(tokens)
    return _voice1_dur_sum(toks_rh), _voice1_dur_sum(toks_lh)


class PositionalEncoding2D(nn.Module):
    """2D Sinusoidal Positional Encoding (IJCV 2026 Eq. 2).

    First `d_model // 2` channels encode horizontal position `x` (width),
    second `d_model // 2` channels encode vertical position `y` (height).
    """

    def __init__(self, d_model: int, max_h: int = 32, max_w: int = 64):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model must be divisible by 4 for 2D PE, got {d_model}")
        self.d_model = d_model
        self.max_h = max_h
        self.max_w = max_w

        half = d_model // 2
        pe = torch.zeros((d_model, max_h, max_w), dtype=torch.float32)
        div = torch.exp(-torch.arange(0.0, half, 2, dtype=torch.float32) / float(half) * math.log(10000.0))

        # x / width in first half channels [0 : half]
        w_pos = torch.arange(0.0, max_w, dtype=torch.float32).unsqueeze(1) * div.unsqueeze(0)  # (W, half/2)
        pe[0:half:2] = torch.sin(w_pos).transpose(0, 1).unsqueeze(1).expand(-1, max_h, -1)
        pe[1:half:2] = torch.cos(w_pos).transpose(0, 1).unsqueeze(1).expand(-1, max_h, -1)

        # y / height in second half channels [half : d_model]
        h_pos = torch.arange(0.0, max_h, dtype=torch.float32).unsqueeze(1) * div.unsqueeze(0)  # (H, half/2)
        pe[half::2] = torch.sin(h_pos).transpose(0, 1).unsqueeze(2).expand(-1, -1, max_w)
        pe[half + 1 :: 2] = torch.cos(h_pos).transpose(0, 1).unsqueeze(2).expand(-1, -1, max_w)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add 2D PE to `x` of shape `(B, C, H, W)`."""
        h, w = x.size(-2), x.size(-1)
        if h > self.max_h or w > self.max_w:
            raise ValueError(f"2D feature map ({h}, {w}) exceeds PE bounds ({self.max_h}, {self.max_w})")
        return x + self.pe[:, :h, :w].to(dtype=x.dtype, device=x.device)


def make_2d_mem_pad_mask(
    valid_pixel_widths: list[int] | torch.Tensor,
    h_e: int,
    w_e: int,
    stride: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build `(B, h_e * w_e)` boolean padding mask (`True` = ignore/padded)."""
    if isinstance(valid_pixel_widths, torch.Tensor):
        widths = valid_pixel_widths.tolist()
    else:
        widths = list(valid_pixel_widths)
    B = len(widths)
    mask = torch.ones((B, h_e, w_e), dtype=torch.bool, device=device)
    for i, w_px in enumerate(widths):
        vw = max(1, min(w_e, int(math.ceil(float(w_px) / float(stride)))))
        mask[i, :, :vw] = False
    return mask.reshape(B, h_e * w_e)


class GrandNext2DNet(nn.Module):
    """DelightOMR v3-NeXt2D: ConvNeXt-3stage + 2D Grid + 2D Sinusoidal PE + 6-layer Transformer Decoder.

    Input convention (aligned with PRAIG SMT ConvNeXt weights):
    - Grayscale normalized as `gray / 255.0` (white background = `1.0`, dark ink = `0.0`);
    - Right-padded with `1.0` to a multiple of `stride=16`.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        d_model: int = 384,
        nhead: int = 8,
        num_decoder_layers: int = 6,
        dim_ff: int = 1536,
        dropout: float = 0.1,
        max_h_feat: int = 32,
        max_w_feat: int = 64,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.arch = "v3_next2d"
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.d_model = int(d_model)
        self.horiz_stride = 16
        self.vert_stride = 16

        next_cfg = ConvNextConfig(
            num_channels=1,
            num_stages=3,
            hidden_sizes=[64, 128, 256],
            depths=[3, 3, 9],
        )
        self.encoder = ConvNextModel(next_cfg)
        self.enc_proj = nn.Linear(256, d_model)
        self.enc_norm = nn.LayerNorm(d_model)
        self.pos2d = PositionalEncoding2D(d_model=d_model, max_h=max_h_feat, max_w=max_w_feat)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.tok_pos = _SinusoidalPosEnc(d_model, max_len=max_seq_len)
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

    def load_convnext_from_smt(self, safetensors_path: str | Path) -> dict:
        """Warm-start ConvNeXt-3stage encoder weights 1-to-1 from MIT-licensed PRAIG SMT safetensors."""
        from safetensors.torch import load_file

        sd = load_file(str(safetensors_path))
        enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        if not enc_sd:
            raise ValueError(f"No 'encoder.*' keys found in {safetensors_path}")
        res = self.encoder.load_state_dict(enc_sd, strict=True)
        return {
            "source": str(safetensors_path),
            "loaded_tensors": len(enc_sd),
            "missing": len(res.missing_keys),
            "unexpected": len(res.unexpected_keys),
            "encoder_params_M": round(sum(p.numel() for p in self.encoder.parameters()) / 1e6, 2),
        }

    def encode_image(self, imgs: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Encode `(B, 1, H, W)` -> flattened 2D memory `(B, H_e * W_e, d_model)` plus `(H_e, W_e)`."""
        feat = self.encoder(pixel_values=imgs).last_hidden_state  # (B, 256, H_e, W_e)
        B, C, H_e, W_e = feat.shape
        # Project channel dim 256 -> d_model, normalize, keep 2D grid, add 2D PE, flatten
        proj = self.enc_norm(self.enc_proj(feat.permute(0, 2, 3, 1)))  # (B, H_e, W_e, d_model)
        grid = self.pos2d(proj.permute(0, 3, 1, 2).contiguous())  # (B, d_model, H_e, W_e)
        mem = grid.flatten(2, 3).permute(0, 2, 1).contiguous()  # (B, H_e * W_e, d_model)
        return mem, H_e, W_e

    def forward(
        self,
        imgs: torch.Tensor,
        tgt_in: torch.Tensor,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mem, _he, _we = self.encode_image(imgs)
        L = tgt_in.size(1)
        x = self.drop(self.tok_pos(self.tok_emb(tgt_in) * math.sqrt(self.d_model)))
        causal = torch.triu(torch.ones((L, L), device=imgs.device, dtype=torch.bool), diagonal=1)
        tgt_pad = tgt_in == self.pad_id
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
        max_len: int = 280,
        eos_id: int = 2,
        mem_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.eval()
        B = imgs.size(0)
        mem, _he, _we = self.encode_image(imgs)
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
        max_len: int = 280,
        eos_id: int = 2,
        mem_pad_mask: torch.Tensor | None = None,
        beat_bonus: tuple[float, float, float] = (1.2, 1.2, 0.6),
    ) -> list[list[int]]:
        if beam_size <= 1:
            return self.generate(imgs, prompt_ids, max_len=max_len, eos_id=eos_id, mem_pad_mask=mem_pad_mask).cpu().tolist()
        self.eval()
        mem_all, _he, _we = self.encode_image(imgs)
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
                    d_rh, d_lh = v3_beat_sums(toks_b)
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
