"""Song structure from the separated stems: vocal vs instrumental blocks, and recurring
melodic phrases (hooks) found by clustering the vocal line."""
from __future__ import annotations

import numpy as np
import librosa


def vocal_blocks(vocals_wav, inst_wav, sr=22050, thr_db=-12, min_gap=2.5, min_len=6.0):
    v, _ = librosa.load(str(vocals_wav), sr=sr)
    i, _ = librosa.load(str(inst_wav), sr=sr)
    hop = sr // 4
    rv = librosa.feature.rms(y=v, frame_length=sr, hop_length=hop)[0]
    ri = librosa.feature.rms(y=i, frame_length=sr, hop_length=hop)[0]
    ratio = 20 * np.log10((rv + 1e-6) / (ri + 1e-6))
    t = np.arange(len(ratio)) * hop / sr
    active = ratio > thr_db
    # runs
    runs, start = [], None
    for k, a in enumerate(active):
        if a and start is None:
            start = t[k]
        if not a and start is not None:
            runs.append([start, t[k]]); start = None
    if start is not None:
        runs.append([start, t[-1]])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if r[1] - r[0] >= min_len]
    dur = len(v) / sr
    blocks, cur = [], 0.0
    for a, b in merged:
        if a - cur > 1.0:
            blocks.append({"start": round(cur, 1), "end": round(a, 1), "kind": "instrumental"})
        blocks.append({"start": round(a, 1), "end": round(b, 1), "kind": "vocal"})
        cur = b
    if dur - cur > 1.0:
        blocks.append({"start": round(cur, 1), "end": round(dur, 1), "kind": "instrumental"})
    return blocks


def _edit(a, b):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1); D[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + (0 if a[i - 1] == b[j - 1] else 1 if abs(a[i-1]-b[j-1]) <= 1 else 1.5))
    return D[n, m] / max(n, m)


def recurring_phrases(phrase_list, interval_fn, thr=0.45, min_occ=2):
    """Cluster phrases by normalised interval edit distance. Returns clusters with
    occurrence times (only clusters that recur)."""
    toks = [interval_fn(p) for p in phrase_list]
    clusters = []
    for k, t in enumerate(toks):
        if len(t) < 4:
            continue
        for c in clusters:
            if _edit(t, toks[c[0]]) < thr:
                c.append(k)
                break
        else:
            clusters.append([k])
    out = []
    for c in clusters:
        if len(c) >= min_occ:
            out.append({"times": [round(phrase_list[k][0].start, 1) for k in c],
                        "spans": [[round(phrase_list[k][0].start, 2), round(phrase_list[k][-1].end, 2)] for k in c],
                        "pitches": [n.pitch for n in phrase_list[c[0]]],
                        "notes": [[round(n.start - phrase_list[c[0]][0].start, 3), round(n.end - n.start, 3), n.pitch]
                                  for n in phrase_list[c[0]]]})
    out.sort(key=lambda x: (-len(x["times"]), x["times"][0]))
    for j, c in enumerate(out):
        c["label"] = f"M{j + 1}"
    return out


def split_long(blocks, chords, max_len=50.0):
    """Split long blocks into roughly equal parts, cutting at chord changes."""
    starts = sorted(c.start for c in chords if c.beats >= 2)
    out = []
    for b in blocks:
        L = b["end"] - b["start"]
        n = int(np.ceil(L / max_len))
        if n <= 1:
            out.append(b); continue
        cuts = [b["start"]]
        for k in range(1, n):
            target = b["start"] + k * L / n
            cuts.append(round(min(starts, key=lambda t: abs(t - target)), 1))
        cuts.append(b["end"])
        for a, e in zip(cuts, cuts[1:]):
            out.append({"start": a, "end": e, "kind": b["kind"]})
    return out
