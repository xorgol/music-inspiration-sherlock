"""Predominant-melody extraction (harmonic-summation salience, Melodia-style but simple)
and note segmentation."""
from __future__ import annotations

import numpy as np
import librosa
import scipy.ndimage as ndi

from .audio_features import Note, SR

HOP = 256
FMIN = librosa.note_to_hz("E2")
BPO = 36
N_BINS = BPO * 5          # E2 .. E7


def salience_f0(y, sr=SR, fmin_melody=librosa.note_to_hz("G3"), fmax_melody=librosa.note_to_hz("C6"),
                harmonics=(1, 2, 3, 4, 5), weights=(1.0, 0.8, 0.64, 0.51, 0.41)):
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=FMIN, n_bins=N_BINS, bins_per_octave=BPO))
    C = librosa.amplitude_to_db(C, ref=np.max)
    C = np.maximum(C + 60, 0)                      # 60 dB dynamic range
    freqs = librosa.cqt_frequencies(N_BINS, fmin=FMIN, bins_per_octave=BPO)
    sal = np.zeros_like(C)
    for h, w in zip(harmonics, weights):
        shift = int(round(BPO * np.log2(h)))
        if shift == 0:
            sal += w * C
        else:
            sal[:-shift] += w * C[shift:]
    band = (freqs >= fmin_melody) & (freqs <= fmax_melody)
    sb = sal[band]
    fb = freqs[band]
    idx = sb.argmax(axis=0)
    f0 = fb[idx]
    peak = sb.max(axis=0)
    # voicing: frames whose peak salience stands out from the band median
    contrast = peak - np.median(sb, axis=0)
    thr = np.percentile(contrast, 35)
    voiced = contrast > thr
    times = librosa.times_like(peak, sr=sr, hop_length=HOP)
    return times, f0, voiced, contrast


def f0_to_notes(times, f0, voiced, min_dur=0.12, max_jump_merge=0.6):
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    # median filter on voiced segments
    m = np.copy(midi)
    m[np.isnan(m)] = 0
    m = ndi.median_filter(m, size=9)
    m[~voiced] = np.nan
    q = np.round(m)
    notes = []
    start = None
    cur = None
    dt = times[1] - times[0]
    for k, p in enumerate(q):
        if np.isnan(p):
            if cur is not None:
                notes.append((start, times[k], cur))
            cur, start = None, None
            continue
        if cur is None:
            cur, start = p, times[k]
        elif p != cur:
            notes.append((start, times[k], cur))
            cur, start = p, times[k]
    if cur is not None:
        notes.append((start, times[-1] + dt, cur))
    notes = [Note(float(s), float(e), int(p), 1.0) for s, e, p in notes if e - s >= min_dur]
    # merge repeated same-pitch notes separated by tiny gaps (vibrato dropouts)
    merged = []
    for n in notes:
        if merged and merged[-1].pitch == n.pitch and n.start - merged[-1].end < 0.08:
            merged[-1].end = n.end
        else:
            merged.append(n)
    return merged


def extract_melody(path, sr=SR):
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    yh = librosa.effects.harmonic(y, margin=2.0)
    times, f0, voiced, contrast = salience_f0(yh, sr)
    return f0_to_notes(times, f0, voiced), (times, f0, voiced)


# --------------------------------------------------------------------------
# Representations
# --------------------------------------------------------------------------

def intervals(notes, max_gap=1.0):
    """Melodic intervals between consecutive notes; phrase breaks (gap > max_gap) -> None."""
    out = []
    for a, b in zip(notes, notes[1:]):
        if b.start - a.end > max_gap:
            out.append(None)
        else:
            out.append(int(np.clip(b.pitch - a.pitch, -12, 12)))
    return out


def phrases(notes, max_gap=0.6, min_notes=5):
    ph, cur = [], [notes[0]] if notes else []
    for a, b in zip(notes, notes[1:]):
        if b.start - a.end > max_gap:
            if len(cur) >= min_notes:
                ph.append(cur)
            cur = [b]
        else:
            cur.append(b)
    if len(cur) >= min_notes:
        ph.append(cur)
    return ph
