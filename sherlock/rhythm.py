"""Rhythm / groove characterisation: tempo candidates, meter (from harmonic rhythm and
accent periodicity), downbeat phase from chord changes, kick/snare bar profiles, and
comparison with a small library of idiomatic groove templates."""
from __future__ import annotations

from collections import Counter

import numpy as np
import librosa

SR = 22050
HOP = 512


def band_onsets(y, sr=SR):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    def env(lo, hi):
        B = librosa.amplitude_to_db(S[(f >= lo) & (f < hi)], ref=np.max)
        d = np.maximum(0, np.diff(B, axis=1)).mean(axis=0)
        return np.concatenate([[0], d])
    return {"kick": env(30, 150), "snare": env(1500, 5000), "hat": env(7000, 11000)}


def harmonic_rhythm(chords, beat_times):
    """Beat index of every chord change and the distribution of chord durations (beats)."""
    bt = np.asarray(beat_times)
    idx = [int(np.argmin(np.abs(bt - c.start))) for c in chords if c.root >= 0 and c.beats >= 2]
    durs = Counter(c.beats for c in chords if c.root >= 0 and c.beats >= 2)
    return idx, durs


def meter_from_changes(change_beats):
    """Which grouping (2,3,4) best explains where chords change, and at which phase?"""
    best = None
    for m in (2, 3, 4):
        ph = Counter(b % m for b in change_beats)
        phase, cnt = ph.most_common(1)[0]
        frac = cnt / max(1, len(change_beats))
        # chance level is 1/m, so compare lift over chance
        lift = frac * m
        if best is None or lift > best[2] + 0.15:
            best = (m, phase, lift, frac)
    return best


def bar_profiles(envs, beat_times, beats_per_cycle, phase, steps_per_beat=4):
    times = librosa.frames_to_time(np.arange(len(next(iter(envs.values())))), sr=SR, hop_length=HOP)
    bt = np.asarray(beat_times)
    starts = list(range(phase, len(bt) - beats_per_cycle, beats_per_cycle))
    out = {}
    for name, e in envs.items():
        prof = np.zeros(beats_per_cycle * steps_per_beat)
        for s in starts:
            grid = []
            for b in range(beats_per_cycle):
                t0, t1 = bt[s + b], bt[s + b + 1]
                grid += list(np.linspace(t0, t1, steps_per_beat, endpoint=False))
            idx = np.clip(np.searchsorted(times, grid), 0, len(e) - 1)
            prof += np.array([e[max(0, i - 1): i + 2].max() for i in idx])
        prof /= max(1, len(starts))
        out[name] = (prof / (prof.max() + 1e-9)).round(2).tolist()
    return out


# Idiomatic groove templates (kick, snare) on a 4-steps-per-beat grid; 1 = hit.
def _t(beats, kick, snare):
    n = beats * 4
    k = np.zeros(n); s = np.zeros(n)
    k[kick] = 1; s[snare] = 1
    return k, s


TEMPLATES = {
    # triple meters (3 beats per bar)
    "waltz (oom-pah-pah, 3/4)":           (3, *_t(3, [0], [4, 8])),
    "rock/pop ballad in 3/4 (kick 1, snare 3)": (3, *_t(3, [0], [8])),
    "folk-rock 3/4 (kick 1, snare 2 & 3)": (3, *_t(3, [0, 6], [4, 8])),
    "slow 6/8 / 12/8 ballad (kick 1, snare 4)": (6, *_t(6, [0], [12])),
    "6/8 'Celtic' / Irish-jig rock (kick 1&4, snare 4)": (6, *_t(6, [0, 12], [12])),
    "Mediterranean / tarantella 6/8 (kick 1,4 snare 3,6)": (6, *_t(6, [0, 12], [8, 20])),
    # duple / quadruple
    "rock backbeat 4/4": (4, *_t(4, [0, 8], [4, 12])),
    "four-on-the-floor 4/4": (4, *_t(4, [0, 4, 8, 12], [4, 12])),
}


def match_templates(kick_prof, snare_prof, beats_per_bar):
    res = []
    k = np.asarray(kick_prof); s = np.asarray(snare_prof)
    for name, (bpb, tk, ts) in TEMPLATES.items():
        if bpb % beats_per_bar and beats_per_bar % bpb:
            continue
        reps = max(1, bpb // beats_per_bar)
        kk = np.tile(k, reps)[: len(tk)]
        ss = np.tile(s, reps)[: len(ts)]
        if len(kk) < len(tk):
            continue
        def corr(a, b):
            a = a - a.mean(); b = b - b.mean()
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        # tolerate a one-step offset between the beat grid and the actual hits
        best = max(0.5 * corr(np.roll(kk, sh), tk) + 0.5 * corr(np.roll(ss, sh), ts)
                   for sh in (-1, 0, 1))
        res.append((round(best, 3), name))
    return sorted(res, reverse=True)


def analyse(path, features):
    y, _ = librosa.load(str(path), sr=SR)
    yp = librosa.effects.percussive(y, margin=2.0)
    oenv = librosa.onset.onset_strength(y=yp, sr=SR, hop_length=HOP)
    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=SR, hop_length=HOP)
    bpms = librosa.tempo_frequencies(tg.shape[0], sr=SR, hop_length=HOP)
    agg = tg.mean(axis=1)
    m = (bpms > 40) & (bpms < 240)
    order = np.argsort(agg[m])[::-1]
    cands = []
    for b in bpms[m][order]:
        if all(abs(b - c) / c > 0.06 for c in cands):
            cands.append(float(b))
        if len(cands) == 4:
            break
    changes, durs = harmonic_rhythm(features.chords, features.beat_times)
    meter, phase, lift, frac = meter_from_changes(changes)
    envs = band_onsets(yp)
    prof = bar_profiles(envs, features.beat_times, meter, phase)
    prof2 = bar_profiles(envs, features.beat_times, 2 * meter, phase)
    tmpl = match_templates(prof2["kick"], prof2["snare"], 2 * meter)
    return {
        "beat_tempo": round(features.tempo, 1),
        "tempogram_peaks": [round(c, 1) for c in cands],
        "chord_duration_beats": dict(sorted(durs.items(), key=lambda x: -x[1])[:6]),
        "meter_from_harmonic_rhythm": meter,
        "meter_phase": phase,
        "meter_lift_over_chance": round(lift, 2),
        "bar_profiles": prof,
        "two_bar_profiles": prof2,
        "swing_ratio": features.swing_ratio,
        "groove_templates": tmpl,
    }
