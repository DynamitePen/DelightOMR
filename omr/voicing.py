"""omr.voicing — 多声部处理:显式 voice(双杆/反杆)与隐式声部分离。

显式:MusicXML <voice> 直接可用。
隐式:按"同声部走向不跳跃"(最小移动链式分配)启发式分离——
    同一时刻按音高分层,相邻时刻层间做最小总位移匹配;
    已知失败模式:声部交叉、同度齐奏、低音大跳(如实记录)。

入口:separate_voices(flat) → [{voice, layer, notes, strengths}]
     strength_offsets(layers) → 声部金字塔偏移(旋律层 +3、低音层 +1、内声部 -2)
"""
import itertools
from collections import defaultdict

import numpy as np


def notes_by_voice(score):
    """显式 voice:优先按 Voice 容器(score.recurse)分组,其次 flat 的 voiceIndex。

    返回 {voice_key: [(onset, note)]};无显式 voice 时 {None: 全部}。
    """
    from music21 import stream

    groups = defaultdict(list)
    voice_containers = list(score.recurse().getElementsByClass(stream.Voice))
    if voice_containers:
        for v in voice_containers:
            for n in v.recurse().notes:
                if n.isRest:
                    continue
                try:
                    off = float(n.getOffsetInHierarchy(score))
                except Exception:
                    off = float(n.offset)
                groups[id(v)].append((off, n))
        for lst in groups.values():
            lst.sort(key=lambda x: x[0])
        return groups
    # 无 Voice 容器:看 note 级 voiceIndex
    for n in score.recurse().notes:
        if n.isRest:
            continue
        try:
            off = float(n.getOffsetInHierarchy(score))
        except Exception:
            off = float(n.offset)
        groups[getattr(n, "voiceIndex", None)].append((off, n))
    for lst in groups.values():
        lst.sort(key=lambda x: x[0])
    return groups


def _midi(n):
    ps = n.pitches if hasattr(n, "pitches") else [n.pitch]
    return [p.midi for p in ps if p]


def separate_implicit(notes_sorted, n_voices=2, unison_tol=1):
    """隐式分离:最小总位移的层间匹配(greedy,逐时刻)。

    输入 [(onset, note)];输出 [{onset, note, layer}]。
    """
    # 按 onset 分组(同一时刻 = 和弦)
    at_onset = defaultdict(list)
    for off, n in notes_sorted:
        at_onset[round(off * 4) / 4].append(n)
    times = sorted(at_onset)

    result = []
    prev = None  # [(midi, layer_idx)]
    for t in times:
        chord = at_onset[t]
        mids = []
        for n in chord:
            for m in _midi(n):
                mids.append(m)
        if not mids:
            continue
        mids.sort()
        # 合并同度
        merged = []
        for m in mids:
            if merged and m - merged[-1] <= unison_tol:
                continue
            merged.append(m)
        k = len(merged)
        if prev is None:
            # 初始:按音高分配到 n_voices 层(从高到低)
            layers = [0] * k
            if k >= n_voices:
                # 尽量均分:第 i 音 → min(i, n_voices-1)
                layers = [min(i, n_voices - 1) for i in range(k)]
            else:
                layers = list(range(k))
            prev = list(zip(merged, layers))
        else:
            best = None
            for perm in itertools.permutations(range(n_voices), min(k, n_voices)):
                # 音按序,层用 perm 前 k 个
                cost = 0
                for i, m in enumerate(merged):
                    layer = perm[i]
                    # 距离 = 与上一时刻同层音的音高差(无则罚)
                    cand = [pm for pm, pl in prev if pl == layer]
                    if cand:
                        cost += min(abs(m - pm) for pm in cand)
                    else:
                        cost += 24
                if best is None or cost < best[0]:
                    best = (cost, perm)
            perm = best[1]
            layers = [perm[i] for i in range(k)]
            prev = list(zip(merged, layers))
        for n, layer in zip(chord, layers):
            result.append({"onset": t, "note": n, "layer": layer})
    return result


def strength_offsets(layers_present, profile=None):
    """声部金字塔:旋律(层号最小=最高声部)+3、低音(层号最大)+1、内声部 -2。"""
    p = profile or {}
    if not layers_present:
        return {}
    top = min(layers_present)
    bottom = max(layers_present)
    out = {}
    for layer in layers_present:
        if layer == top:
            out[layer] = 3.0 * p.get("voicing", 1.0)
        elif layer == bottom and layer != top:
            out[layer] = 1.0 * p.get("voicing", 1.0)
        else:
            out[layer] = -2.0 * p.get("voicing", 1.0)
    return out
