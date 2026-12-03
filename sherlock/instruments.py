"""Transcription of the separated instrument stems.

Pitched stems (bass, guitar, piano, other) use basic-pitch (Apache-2.0) with its default
thresholds; the bass is reduced to its lowest line. Drums use onset peaks in three bands of the
drum stem, mapped to General MIDI kick / snare / closed hi-hat. The browser version implements
the same steps in docs/app/js/instruments.js.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# per-instrument frequency limits for basic-pitch (Hz); None = full range
PITCH_RANGE = {"bass": (30.0, 400.0), "guitar": (70.0, 1400.0), "piano": (None, None), "other": (None, None)}
DRUM_BANDS = {36: (30, 150), 38: (1500, 5000), 42: (7000, 11000)}    # GM note: (lo Hz, hi Hz)
DRUM_SR, DRUM_NFFT, DRUM_HOP = 22050, 2048, 256


def lowest_line(notes):
    """Monophonic reduction for bass: where notes overlap keep the lowest one."""
    out = []
    for n in sorted(notes, key=lambda n: (n[0], n[2])):
        if out and n[0] < out[-1][1] - 0.03:
            if n[2] < out[-1][2]:
                out[-1][1] = n[0]
                if out[-1][1] - out[-1][0] < 0.05:
                    out.pop()
            else:
                continue
        out.append(list(n))
    return out


def join_repeats(notes, gap=0.015):
    """basic-pitch splits a held note wherever its onset detector fires again inside it, leaving
    same-pitch fragments that touch (gap 0 or one 12 ms frame). Join them; a note played again
    after a real gap stays separate."""
    out, last = [], {}
    for n in sorted(notes, key=lambda n: (n[0], n[2])):
        j = last.get(n[2])
        if j is not None and n[0] - out[j][1] <= gap:
            out[j][1] = max(out[j][1], n[1])
            out[j][3] = max(out[j][3], n[3])
        else:
            last[n[2]] = len(out)
            out.append(list(n))
    return out


def transcribe_pitched(wav: Path, kind: str):
    """-> [[start s, end s, midi, velocity]]"""
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    lo, hi = PITCH_RANGE[kind]
    _, _, events = predict(str(wav), ICASSP_2022_MODEL_PATH, onset_threshold=0.5, frame_threshold=0.3,
                           minimum_note_length=127.70, minimum_frequency=lo, maximum_frequency=hi)
    notes = [[round(float(s), 3), round(float(e), 3), int(p), int(round(127 * float(a)))]
             for s, e, p, a, *_ in events]
    notes = join_repeats(notes)
    notes = lowest_line(notes) if kind == "bass" else notes
    for n in notes:
        n[3] = max(30, min(127, n[3]))
    return notes


def drum_onsets(y, sr=DRUM_SR):
    """y: mono drum stem at 22050 Hz -> [[time s, GM note, velocity]]"""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=DRUM_NFFT, hop_length=DRUM_HOP, window="hann", center=True))
    f = np.fft.rfftfreq(DRUM_NFFT, 1 / sr)
    hits = []
    for note, (lo, hi) in DRUM_BANDS.items():
        e = S[(f >= lo) & (f < hi)].sum(0)
        env = np.maximum(0, np.diff(np.log(e + 1e-6), prepend=np.log(e[0] + 1e-6)))
        env = env * (e > 0.02 * e.max())                     # ignore flux in near-silence
        hits += [[t, note, v] for t, v in _peaks(env, sr / DRUM_HOP)]
    return sorted(hits)


def _peaks(env, fps, k=1.5, min_gap=0.07, radius=3):
    """Local maxima above mean + k*std, at least min_gap apart -> [(time s, velocity)]"""
    thr = env.mean() + k * env.std()
    top = np.percentile(env[env > thr], 95) if (env > thr).any() else 1.0
    out, last = [], -1e9
    for t in range(len(env)):
        v = env[t]
        if v < thr or v < env[max(0, t - radius):t + radius + 1].max():
            continue
        if t / fps - last < min_gap:
            continue
        last = t / fps
        out.append((round(t / fps, 3), int(max(40, min(127, 40 + 87 * v / top)))))
    return out
