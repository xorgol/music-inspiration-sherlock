"""Chord-progression matching against the ChoCo index.

Chords are encoded relative to the *relative-major* tonic of each song (so a minor-key
i–bVI–bVII and a major-key vi–IV–V are the same thing, and annotators' choice between
relative keys doesn't matter). Evidence for a match is measured in bits of surprisal
under a corpus trigram model: sharing a very common loop is worth little; sharing an
unusual passage is worth a lot.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .theory import (dedupe, roman, core_quality, parse_key, relative_major,
                     degree_tokens, DEG, ROMAN)


# --------------------------------------------------------------------------
# Query-side cleaning
# --------------------------------------------------------------------------

def clean_chords(chords, min_beats=2):
    """Merge chord events shorter than `min_beats` into the previous one and collapse
    to triad families. Returns [(root, 'M'|'m'|'d', start, end)]."""
    out = []
    for c in chords:
        if c.root < 0:
            continue
        if c.beats < min_beats and out:
            out[-1] = (out[-1][0], out[-1][1], out[-1][2], c.end)
            continue
        q = core_quality(c.quality)
        if out and out[-1][0] == c.root and out[-1][1] == q:
            out[-1] = (out[-1][0], q, out[-1][2], c.end)
        else:
            out.append((c.root, q, c.start, c.end))
    return out


def tonic_from_chords(clean, key_tonic, key_mode):
    """Pick between the profile key and its relative using tonic-chord duration
    and whether the piece opens on it."""
    dur = Counter()
    for r, q, s, e in clean:
        dur[(r, q)] += e - s
    if key_mode == "maj":
        maj, mino = key_tonic, (key_tonic + 9) % 12
    else:
        mino, maj = key_tonic, (key_tonic + 3) % 12
    first = (clean[0][0], clean[0][1]) if clean else None
    s_maj = dur[(maj, "M")] + (30 if first == (maj, "M") else 0)
    s_min = dur[(mino, "m")] + (30 if first == (mino, "m") else 0)
    return (maj, "maj") if s_maj >= s_min else (mino, "min")


def roman_seq(clean, tonic):
    return [roman(r, {"m": "min", "d": "dim"}.get(q, "maj"), tonic) for r, q, *_ in clean]


def deg_to_roman(tok: str, tonic_mode: str) -> str:
    """'6m' (relative-major frame) -> Roman numeral in the song's own mode."""
    deg = DEG.index(tok[:-1])
    q = tok[-1]
    if tonic_mode == "min":
        deg = (deg - 9) % 12
    r = ROMAN[deg]
    return r.lower() + ("°" if q == "d" else "") if q in "md" else r


# --------------------------------------------------------------------------
# Corpus index
# --------------------------------------------------------------------------

class HarmonyIndex:
    def __init__(self, rows, nmin=3, nmax=8):
        self.rows, self.tokens = [], []
        self.nmin, self.nmax = nmin, nmax
        self.df = Counter()
        self.postings = defaultdict(set)
        for r in rows:
            k = parse_key(r.get("key"))
            if k is None:
                continue
            t = degree_tokens(r["seq"], relative_major(*k))
            i = len(self.rows)
            self.rows.append(r)
            self.tokens.append(t)
            grams = set()
            for n in range(nmin, nmax + 1):
                for j in range(len(t) - n + 1):
                    grams.add(tuple(t[j:j + n]))
            for g in grams:
                self.df[g] += 1
                self.postings[g].add(i)
        self.N = len(self.rows)
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        for t in self.tokens:
            self.uni.update(t)
            self.bi.update(zip(t, t[1:]))
            self.tri.update(zip(t, t[1:], t[2:]))
        self.V = len(self.uni)
        self.total = sum(self.uni.values())

    def surprisal(self, toks):
        """-log2 P(toks) under an interpolated trigram model (bits)."""
        s = 0.0
        for k, t in enumerate(toks):
            p1 = (self.uni[t] + 1) / (self.total + self.V)
            p = p1
            if k >= 1:
                c = toks[k - 1]
                p2 = (self.bi[(c, t)] + 0.1) / (self.uni[c] + 0.1 * self.V)
                p = 0.3 * p1 + 0.7 * p2
            if k >= 2:
                c2 = (toks[k - 2], toks[k - 1])
                p3 = (self.tri[(c2[0], c2[1], t)] + 0.1) / (self.bi[c2] + 0.1 * self.V)
                p = 0.1 * p1 + 0.3 * p2 + 0.6 * p3
            s -= math.log2(p)
        return s

    def doc_freq(self, gram):
        return self.df.get(tuple(gram), 0)


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def _period_cap(seg):
    """A passage that just repeats a loop is only as informative as one loop + 1."""
    L = len(seg)
    for p in range(1, L):
        if all(seg[k] == seg[k % p] for k in range(L)) and L > p + 1:
            return p + 1
    return L


def maximal_matches(a, b, min_len=4):
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    found = {}
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                L = prev[j - 1] + 1
                cur[j] = L
        for j in range(1, m + 1):
            L = cur[j]
            if L >= min_len and (i == n or j == m or a[i] != b[j]):
                s = i - L
                L2 = _period_cap(a[s:s + L])
                if L2 >= min_len:
                    key = tuple(a[s:s + L2])
                    if key not in found:
                        found[key] = (s, j - L, L2)
        prev = cur
    return list(found.values())


import re as _re


def norm_title(t: str) -> str:
    """'01_-_Two_of_Us' / 'Hello Adele (Gig)' / 'Hello (Adele)' -> 'two of us' / 'hello'."""
    t = t.lower().replace("_", " ")
    t = _re.sub(r"^\s*\d+\s*(-\s*)?", "", t)
    t = _re.sub(r"\(.*?\)|\[.*?\]", " ", t)
    t = _re.sub(r"[^a-z0-9\u00c0-\uffff ]", " ", t)
    t = _re.sub(r"\b(the|a|an|gig|version|live|new|\d+)\b", " ", t)
    words = t.split()
    return " ".join(words[:2])


def match_tokens(index: HarmonyIndex, toks, top=10, min_n=4, max_df_frac=0.05, exclude_title=None):
    """Rank corpus songs by the surprisal of the passages they share with `toks`."""
    if len(toks) < min_n:
        return []
    cand = Counter()
    for n in range(min_n, index.nmax + 1):
        for j in range(len(toks) - n + 1):
            g = tuple(toks[j:j + n])
            post = index.postings.get(g)
            if not post or len(post) > max_df_frac * index.N:
                continue
            w = math.log(index.N / len(post)) * n
            for i in post:
                cand[i] += w
    results = []
    for i, _ in cand.most_common(top * 20):
        if exclude_title and norm_title(index.rows[i]["title"]) == exclude_title:
            continue
        ms = maximal_matches(toks, index.tokens[i], min_len=min_n)
        if not ms:
            continue
        scored = sorted(((index.surprisal(toks[a:a + L]), a, b, L) for a, b, L in ms), reverse=True)
        ev = scored[0][0] + 0.5 * sum(s[0] for s in scored[1:3])
        results.append((ev, scored[0], i))
    results.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for ev, (bits, a, b, L), i in results:
        r = index.rows[i]
        key = norm_title(r["title"]) or str(i)
        if key in seen:
            continue
        seen.add(key)
        out.append({"evidence_bits": round(ev, 1), "best_bits": round(bits, 1), "length": L,
                    "q_start": a, "shared": toks[a:a + L],
                    "title": r["title"], "artist": r["artist"], "partition": r["partition"],
                    "key": r["key"], "idx": i})
        if len(out) >= top:
            break
    return out


# --------------------------------------------------------------------------
# Loops / idioms
# --------------------------------------------------------------------------

def find_loops(toks, lengths=(3, 4), min_count=3):
    """Most frequent cyclic chord loops in degree tokens, rotation-normalised."""
    loops = Counter()
    for L in lengths:
        for j in range(len(toks) - L + 1):
            w = toks[j:j + L]
            if len(set(w)) < L:
                continue
            rots = [tuple(w[k:] + w[:k]) for k in range(L)]
            loops[min(rots)] += 1
    # drop loops that are rotations/sub-loops explained by more frequent ones? keep simple
    return [(l, c) for l, c in loops.most_common() if c >= min_count]


def loop_stats(index: HarmonyIndex, loop, reps=2, examples=8,
               prefer=("billboard", "isophonics", "rock-corpus", "uspop2002", "rwc-pop",
                       "robbie-williams", "chordify")):
    """Share of corpus songs that cycle through `loop` at least `reps` times
    (any rotation), with well-known examples first."""
    L = len(loop)
    hits = set()
    for k in range(L):
        rot = list(loop[k:] + loop[:k])
        g = tuple((rot * (reps + 1))[: min(L * reps, index.nmax)])
        hits |= index.postings.get(g, set())
    ex, seen = [], set()
    for i in sorted(hits, key=lambda i: (index.rows[i]["partition"] not in prefer,
                                         not index.rows[i]["artist"], index.rows[i]["title"])):
        r = index.rows[i]
        t = r["title"].lower().strip()
        if not t or t in seen:
            continue
        seen.add(t)
        ex.append(f'{r["title"]} — {r["artist"]}' if r["artist"] else r["title"])
        if len(ex) >= examples:
            break
    return len(hits) / index.N, len(hits), ex


def null_evidence(index: HarmonyIndex, lengths, n=60, seed=0):
    """Top-match evidence for random corpus excerpts used as queries (their own title
    excluded). A match for the query track is only interesting above this distribution."""
    import random
    rng = random.Random(seed)
    pool = [i for i, t in enumerate(index.tokens) if len(t) >= 12 and index.rows[i]["title"]]
    vals = []
    for k in range(n):
        i = rng.choice(pool)
        L = min(rng.choice(lengths), len(index.tokens[i]))
        s = rng.randrange(0, len(index.tokens[i]) - L + 1)
        m = match_tokens(index, index.tokens[i][s:s + L], top=1,
                         exclude_title=norm_title(index.rows[i]["title"]))
        vals.append(m[0]["evidence_bits"] if m else 0.0)
    return vals
