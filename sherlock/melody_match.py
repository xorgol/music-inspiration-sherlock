"""Transposition-invariant melodic matching (interval n-grams + surprisal scoring)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .harmony import maximal_matches


def fix_octaves(notes, max_leap=9):
    """Fold isolated octave errors from the pitch tracker back next to their neighbours."""
    p = [n.pitch for n in notes]
    for k in range(1, len(p)):
        d = p[k] - p[k - 1]
        if abs(d) > max_leap:
            for s in (-12, 12, -24, 24):
                if abs(p[k] + s - p[k - 1]) <= max_leap:
                    p[k] += s
                    break
    for n, q in zip(notes, p):
        n.pitch = q
    return notes


def collapse(pitches):
    out = []
    for x in pitches:
        if not out or out[-1] != x:
            out.append(x)
    return out


def to_intervals(pitches):
    return [int(np.clip(b - a, -12, 12)) for a, b in zip(pitches, pitches[1:])]


class MelodyIndex:
    def __init__(self, rows, nmin=5, nmax=10):
        self.rows = rows
        self.nmin, self.nmax = nmin, nmax
        self.tokens = [to_intervals(collapse(r["pitches"])) for r in rows]
        self.postings = defaultdict(set)
        for i, t in enumerate(self.tokens):
            for j in range(len(t) - nmin + 1):
                self.postings[tuple(t[j:j + nmin])].add(i)
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        for t in self.tokens:
            self.uni.update(t)
            self.bi.update(zip(t, t[1:]))
            self.tri.update(zip(t, t[1:], t[2:]))
        self.V = 25
        self.total = sum(self.uni.values())
        self.N = len(rows)

    def surprisal(self, toks):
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

    def match(self, toks, top=5, min_len=None, max_post=3000):
        min_len = min_len or self.nmin
        cand = Counter()
        for j in range(len(toks) - self.nmin + 1):
            post = self.postings.get(tuple(toks[j:j + self.nmin]))
            if not post or len(post) > max_post:
                continue
            w = math.log(self.N / len(post))
            for i in post:
                cand[i] += w
        res = []
        for i, _ in cand.most_common(top * 20):
            ms = maximal_matches(toks, self.tokens[i], min_len=min_len)
            if not ms:
                continue
            sc = sorted(((self.surprisal(toks[a:a + L]), a, b, L) for a, b, L in ms), reverse=True)
            res.append((sc[0][0], sc[0], i))
        res.sort(key=lambda x: -x[0])
        out, seen = [], set()
        for bits, (_, a, b, L), i in res:
            r = self.rows[i]
            k = (r["title"].lower(), r["collection"])
            if k in seen:
                continue
            seen.add(k)
            out.append({"bits": round(bits, 1), "notes": L + 1, "q_start": a, "c_start": b,
                        "intervals": toks[a:a + L], "title": r["title"], "composer": r["composer"],
                        "collection": r["collection"], "file": r["file"], "idx": i})
            if len(out) >= top:
                break
        return out


def null_distribution(index: MelodyIndex, phrase_tokens, n_perm=3, seed=0):
    """Best-match bits for 'fake' phrases with the same interval statistics:
    inverted, retrograde, and shuffled-within-phrase versions. A real match must beat these."""
    rng = np.random.default_rng(seed)
    vals = []
    for toks in phrase_tokens:
        variants = [[-x for x in toks], toks[::-1]]
        for _ in range(n_perm):
            t = list(toks)
            rng.shuffle(t)
            variants.append(t)
        for v in variants:
            m = index.match(v, top=1)
            vals.append(m[0]["bits"] if m else 0.0)
    return np.array(vals)
