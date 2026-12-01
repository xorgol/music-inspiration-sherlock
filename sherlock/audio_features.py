"""Audio feature extraction: beats, key, chords, structure, melody.

Everything here is built on librosa + Spotify's basic-pitch (ONNX), so it runs
on CPU without source separation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import librosa

from .theory import (PITCHES, CHORD_QUALITIES, chord_templates, estimate_key,
                     chord_name)

SR = 22050
HOP = 512


@dataclass
class ChordEvent:
    start: float
    end: float
    root: int          # pitch class 0..11, -1 = no chord
    quality: str       # 'maj', 'min', '7', 'N'
    label: str
    beats: int


@dataclass
class Segment:
    start: float
    end: float
    label: str         # A, B, C… (repeated sections share a letter)


@dataclass
class Note:
    start: float
    end: float
    pitch: int         # MIDI
    velocity: float


@dataclass
class TrackFeatures:
    path: str
    duration: float
    tempo: float
    beat_times: list[float]
    downbeat_guess: list[float]
    meter_guess: int
    key_tonic: int
    key_mode: str
    key_confidence: float
    chords: list[ChordEvent]
    segments: list[Segment]
    melody: list[Note] = field(default_factory=list)
    onset_pattern: list[float] = field(default_factory=list)   # 16-step bar profile
    swing_ratio: float | None = None

    def to_json(self, path: Path):
        d = asdict(self)
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def from_json(path: Path) -> "TrackFeatures":
        d = json.loads(Path(path).read_text())
        d["chords"] = [ChordEvent(**c) for c in d["chords"]]
        d["segments"] = [Segment(**s) for s in d["segments"]]
        d["melody"] = [Note(**n) for n in d["melody"]]
        return TrackFeatures(**d)


# --------------------------------------------------------------------------
# Rhythm
# --------------------------------------------------------------------------

def beats_and_meter(y_perc, sr):
    tempo, beats = librosa.beat.beat_track(y=y_perc, sr=sr, hop_length=HOP, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=HOP)

    # meter: compare accent periodicity of 3 vs 4 on beat-synchronous onsets
    bsync = librosa.util.sync(onset_env[None], beats, aggregate=np.max)[0]
    best = (4, 0, -np.inf)
    for m in (3, 4):
        for phase in range(m):
            acc = bsync[phase::m].mean() - bsync.mean()
            if acc > best[2]:
                best = (m, phase, acc)
    meter, phase, _ = best
    downbeats = beat_times[phase::meter]
    return tempo, beat_times, downbeats, meter, onset_env


def onset_bar_profile(onset_env, downbeats, sr, steps=16):
    """Average onset strength on a `steps`-grid inside each bar."""
    times = librosa.times_like(onset_env, sr=sr, hop_length=HOP)
    prof = np.zeros(steps)
    n = 0
    for a, b in zip(downbeats[:-1], downbeats[1:]):
        grid = np.linspace(a, b, steps, endpoint=False)
        idx = np.searchsorted(times, grid)
        idx = np.clip(idx, 0, len(onset_env) - 1)
        # take local max in a small window around each grid point
        w = max(1, int(0.02 * sr / HOP))
        vals = [onset_env[max(0, i - w): i + w + 1].max() for i in idx]
        prof += np.array(vals)
        n += 1
    if n:
        prof /= n
    if prof.max() > 0:
        prof /= prof.max()
    return prof


def swing_estimate(onset_env, beat_times, sr):
    """Ratio of where the off-beat 8th falls inside the beat (0.5 straight, ~0.66 swung)."""
    times = librosa.times_like(onset_env, sr=sr, hop_length=HOP)
    pos = []
    for a, b in zip(beat_times[:-1], beat_times[1:]):
        m = (times > a + 0.3 * (b - a)) & (times < a + 0.8 * (b - a))
        if m.sum() < 3:
            continue
        seg = onset_env[m]
        if seg.max() < np.percentile(onset_env, 70):
            continue
        t = times[m][np.argmax(seg)]
        pos.append((t - a) / (b - a))
    return float(np.median(pos)) if pos else None


# --------------------------------------------------------------------------
# Harmony
# --------------------------------------------------------------------------

def beat_chroma(y_harm, sr, beat_frames):
    C = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP, bins_per_octave=36)
    # bass chroma emphasises roots
    Cb = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                                    n_octaves=3, bins_per_octave=36)
    Cs = librosa.util.sync(C, beat_frames, aggregate=np.median)
    Cbs = librosa.util.sync(Cb, beat_frames, aggregate=np.median)
    return C, Cs, Cbs


def recognise_chords(Cs, Cbs, self_prob=0.75):
    labels, T = chord_templates()          # T: (n_chords, 12) ; last = N
    X = Cs / (np.linalg.norm(Cs, axis=0, keepdims=True) + 1e-9)
    Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    sim = Tn @ X                            # cosine similarity
    # bass bonus: root present in bass
    Xb = Cbs / (Cbs.max(axis=0, keepdims=True) + 1e-9)
    for i, (root, q) in enumerate(labels):
        if root >= 0:
            sim[i] += 0.15 * Xb[root]
    energy = Cs.sum(axis=0)
    sim[-1] = 0.55 + 0.4 * (energy < np.percentile(energy, 5))
    prob = np.exp(12 * sim)
    prob /= prob.sum(axis=0, keepdims=True)
    n = len(labels)
    trans = np.full((n, n), (1 - self_prob) / (n - 1))
    np.fill_diagonal(trans, self_prob)
    path = librosa.sequence.viterbi(prob, trans)
    return [labels[i] for i in path]


def chord_events(beat_labels, beat_times, duration):
    bt = list(beat_times) + [duration]
    events = []
    for i, (root, q) in enumerate(beat_labels):
        if events and events[-1].root == root and events[-1].quality == q:
            events[-1].end = bt[i + 1]
            events[-1].beats += 1
        else:
            events.append(ChordEvent(bt[i], bt[i + 1], root, q, chord_name(root, q), 1))
    return events


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------

def structure(y_harm, sr, beat_frames, beat_times, duration, n_segments=None):
    C = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP)
    M = librosa.feature.mfcc(y=y_harm, sr=sr, hop_length=HOP, n_mfcc=13)
    F = np.vstack([librosa.util.sync(C, beat_frames), librosa.util.sync(M, beat_frames) / 50])
    F = librosa.feature.stack_memory(F, n_steps=4, mode="edge")
    if n_segments is None:
        n_segments = int(np.clip(duration / 22, 6, 18))
    bounds = librosa.segment.agglomerative(F, n_segments)
    bt = np.concatenate([beat_times, [duration]])
    bounds = sorted(set(bounds.tolist()))
    segs_f = []
    for a, b in zip(bounds, bounds[1:] + [F.shape[1]]):
        if b > a:
            segs_f.append((a, b, F[:, a:b].mean(axis=1)))
    # label by clustering segment means
    means = np.array([s[2] for s in segs_f])
    means = (means - means.mean(0)) / (means.std(0) + 1e-9)
    labels = []
    protos = []
    for m in means:
        d = [np.linalg.norm(m - p) / np.sqrt(len(m)) for p in protos]
        if d and min(d) < 0.75:
            labels.append(chr(65 + int(np.argmin(d))))
        else:
            protos.append(m)
            labels.append(chr(65 + len(protos) - 1))
    return [Segment(float(bt[a]), float(bt[min(b, len(bt) - 1)]), lab)
            for (a, b, _), lab in zip(segs_f, labels)]


# --------------------------------------------------------------------------
# Melody
# --------------------------------------------------------------------------

def transcribe_melody(path, min_pitch=52, max_pitch=88):
    """Polyphonic transcription with basic-pitch, then a 'skyline' top line
    restricted to a vocal-ish range."""
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    _, midi, note_events = predict(str(path), ICASSP_2022_MODEL_PATH.with_suffix(".onnx")
                                   if hasattr(ICASSP_2022_MODEL_PATH, "with_suffix") else ICASSP_2022_MODEL_PATH,
                                   onset_threshold=0.5, frame_threshold=0.3,
                                   minimum_note_length=100)
    notes = [Note(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in note_events
             if min_pitch <= p <= max_pitch]
    notes.sort(key=lambda n: (n.start, -n.pitch))
    # skyline: at each onset keep the highest, drop notes overlapped by a higher note
    sky: list[Note] = []
    for n in notes:
        if sky and abs(n.start - sky[-1].start) < 0.05:
            if n.pitch > sky[-1].pitch:
                sky[-1] = n
            continue
        if sky and n.start < sky[-1].end - 0.05 and n.pitch < sky[-1].pitch:
            continue
        if sky and sky[-1].end > n.start:
            sky[-1].end = n.start
        sky.append(n)
    return sky, midi


# --------------------------------------------------------------------------

def extract(path: str | Path, with_melody=True, midi_out: Path | None = None) -> TrackFeatures:
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    duration = len(y) / sr
    y_harm, y_perc = librosa.effects.hpss(y)

    tempo, beat_times, downbeats, meter, onset_env = beats_and_meter(y_perc, sr)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP)

    C, Cs, Cbs = beat_chroma(y_harm, sr, beat_frames)
    tonic, mode, kconf = estimate_key(C.mean(axis=1))
    # librosa.util.sync adds a leading segment before the first beat
    lab = recognise_chords(Cs, Cbs)
    times = np.concatenate([[0.0], beat_times])[: len(lab)]
    chords = chord_events(lab, times, duration)

    segs = structure(y_harm, sr, beat_frames, beat_times, duration)
    prof = onset_bar_profile(onset_env, downbeats, sr, steps=4 * meter if meter == 4 else 12)
    swing = swing_estimate(onset_env, beat_times, sr)

    melody = []
    if with_melody:
        melody, midi = transcribe_melody(path)
        if midi_out is not None:
            midi.write(str(midi_out))

    return TrackFeatures(str(path), duration, tempo, beat_times.tolist(), downbeats.tolist(), meter,
                         tonic, mode, kconf, chords, segs, melody, prof.tolist(), swing)
