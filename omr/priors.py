"""omr.priors — 乐理先验渲染层:基于谱面可计算特征的力度塑形(零训练,与 ODF 同源)。

来源:docs/06-乐理先验与力度建模.md 的先验目录(用户整理 + Grove/Neumann 等)。

设计:
    - 每个先验是一个小函数,对每个音符给出 velocity 偏移 δ(在基础力度曲线上叠加);
    - 权重可配置(profile),支持"无先验 vs 有先验"消融;
    - 所有 δ 求和后向均值平移(避免整体漂移),再 clamp 到 [1,127]。

已实现的先验(按目录编号):
    P1 旋律走向(局部窗口趋势);P2 大跳强调;P3 重复音(递增/回声);
    P4 小节律动(2/4、3/4、4/4、6/8);P5 弱起拍;P6 切分/附点短音;
    P7 连线衰减(双音叹息 + 长连线);P8 长音呼吸;P9 句尾收束;
    P10 临时升降音;P11 织体密度。
"""
from collections import defaultdict

import numpy as np

DEFAULT_PROFILE = {
    "contour": 0.6,        # P1 上行渐强(声部内)
    "leap": 1.0,           # P2 大跳强调(偏移幅度系数)
    "repeat": 0.8,         # P3 重复音递增
    "meter": 1.0,          # P4 小节律动
    "anacrusis": 1.0,      # P5 弱起拍
    "syncopation": 0.8,    # P6 切分重音
    "slur": 1.0,           # P7 连线衰减
    "long_note": 0.8,      # P8 长音呼吸
    "phrase_end": 0.8,     # P9 句尾收束
    "accidental": 0.6,     # P10 临时升降
    "texture": 0.5,        # P11 织体密度
    "voicing": 1.0,        # A3 声部金字塔(旋律>低音>内声部)
}


def notes_with_ctx(flat):
    """音符按 onset 排序,附带索引与上下文。"""
    ns = [n for n in flat.notes if not n.isRest]
    ns.sort(key=lambda n: float(n.getOffsetInHierarchy(flat)))
    pitches = []
    for n in ns:
        p = n.pitches[0] if hasattr(n, "pitches") else n.pitch
        pitches.append(p.midi if p else None)
    return ns, pitches


def apply_priors(flat, profile: dict | None = None, score=None) -> dict:
    """返回 {id(note): delta}。score 提供时做声部级 P1/A3(显式 Voice 容器)。"""
    p = dict(DEFAULT_PROFILE)
    if profile:
        p.update(profile)
    ns, pitches = notes_with_ctx(flat)
    deltas = defaultdict(float)
    offsets = [float(n.getOffsetInHierarchy(flat)) for n in ns]
    durs = [float(n.quarterLength) for n in ns]
    n = len(ns)
    if n == 0:
        return {}

    # ---- P1 旋律走向:声部内 ±4 音符窗口趋势(显式 voice 优先,否则整谱)----
    if p.get("contour"):
        from omr.voicing import notes_by_voice
        if score is not None:
            groups = notes_by_voice(score)
        else:
            groups = None
        use_groups = groups if (groups is not None and len(groups) > 1
                                and None not in groups) else {None: [(0, x) for x in ns]}
        for _vid, items in use_groups.items():
            sns = [x[1] for x in items]
            sp = []
            for x in sns:
                ps = x.pitches if hasattr(x, "pitches") else [x.pitch]
                sp.append(ps[0].midi if ps else None)
            window = 4
            for i in range(len(sns)):
                lo, hi = max(0, i - window), min(len(sns), i + window + 1)
                seg = [sp[j] for j in range(lo, hi) if sp[j] is not None]
                if len(seg) < 3:
                    continue
                a = np.mean(seg[: len(seg) // 2])
                b = np.mean(seg[len(seg) // 2:])
                if sp[i] is not None:
                    deltas[sns[i]] += np.clip((b - a) * 0.25, -4, 4) * p["contour"]

    # ---- A3 声部金字塔:旋律层 +3、低音层 +1、内声部 -2(显式 voice)----
    if p.get("voicing") and score is not None:
        from omr.voicing import notes_by_voice, strength_offsets
        groups = notes_by_voice(score)
        if len(groups) > 1 and None not in groups:
            voice_mean = {}
            for vid, items in groups.items():
                mids = []
                for _o, x in items:
                    ps = x.pitches if hasattr(x, "pitches") else [x.pitch]
                    if ps and ps[0]:
                        mids.append(ps[0].midi)
                voice_mean[vid] = np.mean(mids) if mids else 60
            order = sorted(voice_mean, key=lambda v: -voice_mean[v])
            rank = {vid: i for i, vid in enumerate(order)}
            v_offsets = strength_offsets(set(rank.values()),
                                         {"voicing": p["voicing"]})
            for vid, items in groups.items():
                for _o, x in items:
                    deltas[x] += v_offsets.get(rank[vid], 0.0)

    # ---- P2 大跳强调:与前音 |Δ| ≥ 9 半音,目标音 +4 ----
    if p.get("leap"):
        for i in range(1, n):
            if pitches[i] is not None and pitches[i - 1] is not None:
                if abs(pitches[i] - pitches[i - 1]) >= 9:
                    deltas[ns[i]] += 4.0 * p["leap"]

    # ---- P3 重复音:同音高连续 ≥3 → 递增 ----
    if p.get("repeat"):
        i = 0
        while i < n:
            j = i
            while j < n and pitches[j] is not None and pitches[j] == pitches[i]:
                j += 1
            if j - i >= 3:
                for k in range(i, j):
                    deltas[ns[k]] += (k - i) * 1.5 * p["repeat"]
            i = max(i + 1, j)

    # ---- P4 小节律动(按 measureNumber + 拍位)----
    if p.get("meter"):
        for i in range(n):
            m = ns[i]
            ts = flat.getElementsByClass("TimeSignature")
            ratio = ts[0].ratioString if ts else "4/4"
            beat = offsets[i] % 4.0
            accent = 0.0
            if ratio == "2/4":
                accent = 2.5 if beat < 1e-6 else -1.0
            elif ratio == "3/4":
                accent = 2.5 if beat < 1e-6 else -1.0
            elif ratio == "4/4":
                accent = 3.0 if beat < 1e-6 else (1.5 if abs(beat - 2.0) < 1e-6 else -0.8)
            elif ratio == "6/8":
                accent = 2.5 if beat < 1e-6 else (1.5 if abs(beat - 2.0) < 1e-6 else -1.0)
            deltas[ns[i]] += accent * p["meter"]

    # ---- P5 弱起拍:首音 onset >0(弱起)时 -2 ----
    if p.get("anacrusis") and offsets and offsets[0] > 1e-6:
        deltas[ns[0]] -= 2.0 * p["anacrusis"]

    # ---- P6 切分/附点短音:十六分且非拍点 → -1.5 ----
    if p.get("syncopation"):
        for i in range(n):
            if durs[i] <= 0.3 and (offsets[i] % 1.0) > 1e-6 and (offsets[i] % 0.5) > 1e-6:
                deltas[ns[i]] -= 1.5 * p["syncopation"]

    # ---- P7 连线衰减:连线首音 +2、末音 -2(双音叹息自然包含其中)----
    if p.get("slur"):
        firsts, lasts = set(), set()
        for n_ in ns:
            try:
                for sp in n_.getSpannerSites("Slur"):
                    f = sp.getFirst()
                    l = sp.getLast()
                    if f:
                        firsts.add(id(f))
                    if l:
                        lasts.add(id(l))
            except Exception:
                pass
        for n_ in ns:
            if id(n_) in firsts:
                deltas[n_] += 3.0 * p["slur"]
            if id(n_) in lasts:
                deltas[n_] -= 3.0 * p["slur"]

    # ---- P8 长音呼吸:时值≥2拍,末尾-2 ----
    if p.get("long_note"):
        for i in range(n):
            if durs[i] >= 2.0:
                deltas[ns[i]] -= 2.0 * p["long_note"]

    # ---- P9 句尾收束:小节内最后一个音符 -2 ----
    if p.get("phrase_end"):
        by_measure = defaultdict(list)
        for i in range(n):
            by_measure[getattr(ns[i], "measureNumber", 0)].append(i)
        for idxs in by_measure.values():
            if idxs:
                deltas[ns[idxs[-1]]] -= 2.0 * p["phrase_end"]

    # ---- P10 临时升降:带变音记号且非调号内 → +2 ----
    if p.get("accidental"):
        key_fifths = None
        ks = flat.getElementsByClass("KeySignature")
        if ks:
            key_fifths = ks[0].sharps
        for i in range(n):
            n_ = ns[i]
            ps = n_.pitches if hasattr(n_, "pitches") else [n_.pitch]
            for pp in ps:
                if pp and pp.accidental and pp.accidental.name != "natural":
                    # 简化:任何显式升降都视为色彩音
                    deltas[n_] += 2.0 * p["accidental"]
                    break

    # ---- P11 织体密度:同拍位音符数变化 ----
    if p.get("texture"):
        from collections import Counter
        density = Counter(round(o * 4) / 4 for o in offsets)
        for i in range(n):
            d = density[round(offsets[i] * 4) / 4]
            deltas[ns[i]] += np.clip((d - 2) * 0.8, -2, 3) * p["texture"]

    # 整体向均值平移,防漂移;键转换为 id(note) 供渲染器查询
    if deltas:
        vals = list(deltas.values())
        shift = sum(vals) / len(vals)
        for k in deltas:
            deltas[k] -= shift
    return {id(k): v for k, v in deltas.items()}
