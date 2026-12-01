"""Small music-theory helpers: chord templates, key finding, Harte-label parsing,
key-relative (Roman numeral) encoding."""
from __future__ import annotations

import re
import numpy as np

PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NOTE_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

CHORD_QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "dim": (0, 3, 6),
}

# Krumhansl–Kessler profiles
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def chord_name(root: int, q: str) -> str:
    if root < 0:
        return "N"
    suffix = {"maj": "", "min": "m", "7": "7", "min7": "m7", "dim": "dim"}.get(q, q)
    return PITCHES[root] + suffix


def chord_templates(qualities=("maj", "min", "7", "min7")):
    labels, T = [], []
    for q in qualities:
        for r in range(12):
            v = np.zeros(12)
            ivs = CHORD_QUALITIES[q]
            for k, iv in enumerate(ivs):
                v[(r + iv) % 12] = 1.0 if k < 3 else 0.6
            v[r] += 0.3
            labels.append((r, q))
            T.append(v)
    labels.append((-1, "N"))
    T.append(np.ones(12) * 0.3)
    return labels, np.array(T)


def estimate_key(chroma_mean):
    best = (0, "maj", -2.0)
    scores = []
    for mode, prof in (("maj", KK_MAJ), ("min", KK_MIN)):
        for t in range(12):
            r = np.corrcoef(chroma_mean, np.roll(prof, t))[0, 1]
            scores.append(r)
            if r > best[2]:
                best = (t, mode, r)
    s = sorted(scores, reverse=True)
    return best[0], best[1], float(s[0] - s[1])


def key_name(tonic: int, mode: str) -> str:
    return PITCHES[tonic] + (" major" if mode == "maj" else " minor")


# --------------------------------------------------------------------------
# Harte chord labels (as used by ChoCo / JAMS)
# --------------------------------------------------------------------------

_root_re = re.compile(r"^([A-G])([b#]*)")


def parse_root(s: str) -> int | None:
    m = _root_re.match(s)
    if not m:
        return None
    pc = NOTE_TO_PC[m.group(1)]
    for c in m.group(2):
        pc += 1 if c == "#" else -1
    return pc % 12


def simplify_quality(qual: str) -> str:
    """Map a Harte quality/shorthand (or interval list) to maj/min/7/min7/dim/other."""
    q = qual.split("/")[0]
    if q.startswith("("):
        ivs = q.strip("()").split(",")
        if "b3" in ivs:
            return "min"
        if "3" in ivs:
            return "maj"
        return "maj"
    q = q.split("(")[0]
    if q in ("", "maj", "maj7", "maj6", "6", "maj9", "add9", "9" if False else "maj(9)", "5", "1",
             "sus2", "sus4", "sus4(b7)", "sus"):
        return "maj"
    if q in ("7", "9", "11", "13", "7sus4", "aug7"):
        return "7"
    if q in ("min", "min6", "minmaj7", "min9", "min11", "min13", "m"):
        return "min"
    if q in ("min7",):
        return "min7"
    if q in ("dim", "dim7", "hdim7"):
        return "dim"
    if q in ("aug",):
        return "maj"
    return "maj"


def _jazz_quality(q: str) -> str:
    """Lead-sheet style suffixes: '-7', 'm', 'min', '^7', 'maj7', 'ø7', 'o', 'dim', '7', 'sus'."""
    q = q.strip()
    if q.startswith(("maj", "^", "M", "Δ")):
        return "maj"
    if q.startswith(("ø", "h", "o", "dim")):
        return "dim"
    if q.startswith(("-", "m", "min")):
        return "min7" if "7" in q else "min"
    if q[:1] in ("7", "9") or q.startswith("13") or q.startswith("11"):
        return "7"
    return "maj"


def parse_harte(label: str):
    """'A:min7/b3' -> (9, 'min7'); 'N'/'X' -> None"""
    if label in ("N", "X", "", None):
        return None
    if ":" in label:
        r, q = label.split(":", 1)
    else:
        m = _root_re.match(label)
        if not m:
            return None
        r, q = label[: m.end()], label[m.end():]
        q = q.split("/")[0]
        root = parse_root(r)
        if root is None:
            return None
        return root, _jazz_quality(q)
    root = parse_root(r)
    if root is None:
        return None
    return root, simplify_quality(q)


def parse_key(s: str | None):
    """Parse ChoCo key strings ('C:major', 'E- major' (music21 flat), 'D-' (iReal minor),
    'Bb-maj' / 'D-min' (Weimar), 'A minor', 'G') -> (tonic_pc, 'maj'|'min') or None."""
    if not s or s in ("N", "None", "X"):
        return None
    s = s.strip()
    mode = "maj"
    if ":" in s:
        r, m = s.split(":", 1)
        mode = "min" if m.lower().startswith("min") else "maj"
        r = r.replace("-", "b")
    elif " " in s:
        r, m = s.split(" ", 1)
        mode = "min" if m.lower().startswith("min") else "maj"
        r = r.replace("-", "b")
    elif s.endswith(("-maj", "-min")):
        r, m = s.rsplit("-", 1)
        mode = "min" if m == "min" else "maj"
    elif s.endswith("-"):
        r, mode = s[:-1], "min"
    elif s.endswith("m") and len(s) <= 3:
        r, mode = s[:-1], "min"
    else:
        r = s
    pc = parse_root(r)
    if pc is None:
        return None
    return pc, mode


def relative_major(tonic: int, mode: str) -> int:
    return tonic if mode == "maj" else (tonic + 3) % 12


DEG = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"]


def degree_tokens(seq, relmaj: int):
    """Chord tokens relative to the relative-major tonic: F-frame Dm -> '6m', Bb -> '4M'.
    Using the relative major makes 'A minor: i-VI-VII' and 'C major: vi-IV-V' identical."""
    return [DEG[(r - relmaj) % 12] + core_quality(q) for r, q in seq]


# --------------------------------------------------------------------------
# Key-relative encodings
# --------------------------------------------------------------------------

ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


def roman(root: int, q: str, tonic: int) -> str:
    deg = (root - tonic) % 12
    r = ROMAN[deg]
    if q in ("min", "min7", "dim"):
        r = r.lower()
    return r + {"maj": "", "min": "", "7": "7", "min7": "7", "dim": "°"}[q]


def core_quality(q: str) -> str:
    """Collapse to triad family for robust matching."""
    return {"maj": "M", "7": "M", "min": "m", "min7": "m", "dim": "d",
            "M": "M", "m": "m", "d": "d"}.get(q, "M")


def transition_tokens(seq):
    """Transposition-invariant tokens: (interval to next root, quality_from, quality_to).
    `seq` is a list of (root, quality) with consecutive duplicates removed."""
    toks = []
    for (r1, q1), (r2, q2) in zip(seq, seq[1:]):
        toks.append(f"{(r2 - r1) % 12}{core_quality(q1)}{core_quality(q2)}")
    return toks


def dedupe(seq):
    out = []
    for c in seq:
        cc = (c[0], core_quality(c[1]))
        if not out or out[-1] != cc:
            out.append(cc)
    return out
