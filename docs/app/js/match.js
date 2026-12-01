// Matching against the reference corpora, ported from sherlock/harmony.py and melody_match.py.
// Instead of a prebuilt postings index the corpus is scanned once per query batch with
// integer n-gram keys, which gives the same candidates and scores.

export const DEG = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"];
const ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"];
export const PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const QS = "Mmd";

// chord token id = degree*3 + quality index (same order as scripts/build_web.py)
export const tokId = (deg, q) => deg * 3 + QS.indexOf(q);
export const tokDeg = id => Math.floor(id / 3);
export const tokQ = id => QS[id % 3];
export const coreQ = q => ({ maj: "M", "7": "M", min: "m", min7: "m", dim: "d", M: "M", m: "m", d: "d" }[q] ?? "M");

// ---------------------------------------------------------------- shared n-gram model
class Trigram {
  constructor(seqs, V) {
    this.uni = new Map(); this.bi = new Map(); this.tri = new Map(); this.total = 0;
    const inc = (m, k) => m.set(k, (m.get(k) || 0) + 1);
    for (const t of seqs) {
      for (let i = 0; i < t.length; i++) {
        inc(this.uni, t[i]); this.total++;
        if (i >= 1) inc(this.bi, t[i - 1] * 64 + t[i]);
        if (i >= 2) inc(this.tri, (t[i - 2] * 64 + t[i - 1]) * 64 + t[i]);
      }
    }
    this.V = V ?? this.uni.size;
  }
  surprisal(toks) {
    let s = 0; const g = (m, k) => m.get(k) || 0;
    for (let k = 0; k < toks.length; k++) {
      const t = toks[k];
      const p1 = (g(this.uni, t) + 1) / (this.total + this.V);
      let p = p1;
      if (k >= 1) {
        const c = toks[k - 1];
        const p2 = (g(this.bi, c * 64 + t) + 0.1) / (g(this.uni, c) + 0.1 * this.V);
        p = 0.3 * p1 + 0.7 * p2;
        if (k >= 2) {
          const c2 = toks[k - 2];
          const p3 = (g(this.tri, (c2 * 64 + c) * 64 + t) + 0.1) / (g(this.bi, c2 * 64 + c) + 0.1 * this.V);
          p = 0.1 * p1 + 0.3 * p2 + 0.6 * p3;
        }
      }
      s -= Math.log2(p);
    }
    return s;
  }
}

function periodCap(seg) {
  const L = seg.length;
  for (let p = 1; p < L; p++) {
    let ok = true;
    for (let k = 0; k < L; k++) if (seg[k] !== seg[k % p]) { ok = false; break; }
    if (ok && L > p + 1) return p + 1;
  }
  return L;
}

/** Maximal common substrings (query start, corpus start, length), loop repetitions capped. */
export function maximalMatches(a, b, minLen, cap = periodCap) {
  const n = a.length, m = b.length;
  let prev = new Int32Array(m + 1), cur = new Int32Array(m + 1);
  const found = new Map();
  for (let i = 1; i <= n; i++) {
    cur.fill(0);
    const ai = a[i - 1];
    for (let j = 1; j <= m; j++) if (ai === b[j - 1]) cur[j] = prev[j - 1] + 1;
    for (let j = 1; j <= m; j++) {
      const L = cur[j];
      if (L >= minLen && (i === n || j === m || a[i] !== b[j])) {
        const s = i - L, L2 = cap(a.slice(s, s + L));
        if (L2 >= minLen) { const key = a.slice(s, s + L2).join(","); if (!found.has(key)) found.set(key, [s, j - L, L2]); }
      }
    }
    [prev, cur] = [cur, prev];
  }
  return [...found.values()];
}

export function normTitle(t) {
  t = String(t || "").toLowerCase().replace(/_/g, " ");
  t = t.replace(/^\s*\d+\s*(-\s*)?/, "").replace(/\(.*?\)|\[.*?\]/g, " ");
  t = t.replace(/[^a-z0-9À-￿ ]/g, " ").replace(/\b(the|a|an|gig|version|live|new|\d+)\b/g, " ");
  return t.split(/\s+/).filter(Boolean).slice(0, 2).join(" ");
}

// ---------------------------------------------------------------- harmony
export class HarmonyCorpus {
  constructor(json) {
    this.rows = json.songs.map(([title, artist, partition, key, s]) => ({ title, artist, partition, key }));
    this.tokens = json.songs.map(r => Array.from(r[4], ch => ch.charCodeAt(0) - 48));
    this.strs = json.songs.map(r => r[4]);
    this.N = this.rows.length;
    this.model = new Trigram(this.tokens);
    this.nmin = 3; this.nmax = 8;
  }

  /** Port of harmony.match_tokens. */
  match(toks, { top = 10, minN = 4, maxDfFrac = 0.05, excludeTitle = null } = {}) {
    if (toks.length < minN) return [];
    const nmax = this.nmax, B = 64;
    // query grams (n = minN..nmax) keyed by integer
    const qkeys = new Map();                // key -> {n, occ}
    for (let n = minN; n <= nmax; n++) for (let j = 0; j + n <= toks.length; j++) {
      let k = n; for (let i = 0; i < n; i++) k = k * B + toks[j + i];
      const e = qkeys.get(k); if (e) e.occ++; else qkeys.set(k, { n, occ: 1, songs: [] });
    }
    // scan corpus
    for (let s = 0; s < this.N; s++) {
      const t = this.tokens[s], seen = new Set();
      for (let j = 0; j < t.length; j++) {
        let k0 = 0;
        for (let n = 1; n <= nmax && j + n <= t.length; n++) {
          k0 = k0 * B + t[j + n - 1];
          if (n < minN) continue;
          const key = n * B ** n + k0;               // same encoding as above (prefix n)
          const e = qkeys.get(key);
          if (e && !seen.has(key)) { seen.add(key); e.songs.push(s); }
        }
      }
    }
    const cand = new Map();
    for (const e of qkeys.values()) {
      const df = e.songs.length;
      if (!df || df > maxDfFrac * this.N) continue;
      const w = Math.log(this.N / df) * e.n * e.occ;
      for (const s of e.songs) cand.set(s, (cand.get(s) || 0) + w);
    }
    const order = [...cand.entries()].sort((a, b) => b[1] - a[1]).slice(0, top * 20);
    const res = [];
    for (const [i] of order) {
      if (excludeTitle && normTitle(this.rows[i].title) === excludeTitle) continue;
      const ms = maximalMatches(toks, this.tokens[i], minN);
      if (!ms.length) continue;
      const sc = ms.map(([a, b, L]) => [this.model.surprisal(toks.slice(a, a + L)), a, b, L]).sort((x, y) => y[0] - x[0]);
      const ev = sc[0][0] + 0.5 * sc.slice(1, 3).reduce((acc, x) => acc + x[0], 0);
      res.push([ev, sc[0], i]);
    }
    res.sort((a, b) => b[0] - a[0]);
    const out = [], seen = new Set();
    for (const [ev, [bits, a, b, L], i] of res) {
      const r = this.rows[i], key = normTitle(r.title) || String(i);
      if (seen.has(key)) continue; seen.add(key);
      out.push({ evidence_bits: Math.round(ev * 10) / 10, best_bits: Math.round(bits * 10) / 10, length: L, q_start: a,
                 shared: toks.slice(a, a + L), title: r.title, artist: r.artist, partition: r.partition, key: r.key, idx: i });
      if (out.length >= top) break;
    }
    return out;
  }

  /** Port of harmony.loop_stats: share of songs cycling the loop (any rotation) at least twice. */
  loopStats(loop, reps = 2, examples = 8) {
    const prefer = ["billboard", "isophonics", "rock-corpus", "uspop2002", "rwc-pop", "robbie-williams", "chordify"];
    const L = loop.length, pats = [];
    for (let k = 0; k < L; k++) {
      const rot = loop.slice(k).concat(loop.slice(0, k));
      const g = Array.from({ length: reps + 1 }, () => rot).flat().slice(0, Math.min(L * reps, this.nmax));
      pats.push(String.fromCharCode(...g.map(x => x + 48)));
    }
    const hits = [];
    for (let s = 0; s < this.N; s++) if (pats.some(p => this.strs[s].includes(p))) hits.push(s);
    const sorted = hits.slice().sort((a, b) => {
      const A = this.rows[a], Bq = this.rows[b];
      return (!prefer.includes(A.partition) - !prefer.includes(Bq.partition)) || (!A.artist - !Bq.artist) || (A.title < Bq.title ? -1 : A.title > Bq.title ? 1 : 0);
    });
    const ex = [], seen = new Set();
    for (const i of sorted) {
      const r = this.rows[i], t = r.title.toLowerCase().trim();
      if (!t || seen.has(t)) continue; seen.add(t);
      ex.push(r.artist ? `${r.title} — ${r.artist}` : r.title);
      if (ex.length >= examples) break;
    }
    return { share: hits.length / this.N, count: hits.length, examples: ex };
  }
}

export function cleanChords(chords, minBeats = 2) {
  const out = [];
  for (const c of chords) {
    if (c.root < 0) continue;
    const last = out[out.length - 1];
    if (c.beats < minBeats && last) { last[3] = c.end; continue; }
    const q = coreQ(c.quality);
    if (last && last[0] === c.root && last[1] === q) last[3] = c.end;
    else out.push([c.root, q, c.start, c.end]);
  }
  return out;
}

export function tonicFromChords(clean, keyTonic, keyMode) {
  const dur = new Map();
  for (const [r, q, s, e] of clean) dur.set(r + q, (dur.get(r + q) || 0) + e - s);
  let maj, mino;
  if (keyMode === "maj") { maj = keyTonic; mino = (keyTonic + 9) % 12; } else { mino = keyTonic; maj = (keyTonic + 3) % 12; }
  const first = clean.length ? clean[0][0] + clean[0][1] : null;
  const sMaj = (dur.get(maj + "M") || 0) + (first === maj + "M" ? 30 : 0);
  const sMin = (dur.get(mino + "m") || 0) + (first === mino + "m" ? 30 : 0);
  return sMaj >= sMin ? [maj, "maj"] : [mino, "min"];
}

export const relativeMajor = (tonic, mode) => mode === "maj" ? tonic : (tonic + 3) % 12;
export const degreeTokens = (seq, rel) => seq.map(([r, q]) => tokId(((r - rel) % 12 + 12) % 12, coreQ(q)));

export function degToRoman(id, mode) {
  let deg = tokDeg(id); const q = tokQ(id);
  if (mode === "min") deg = (deg - 9 + 12) % 12;
  const r = ROMAN[deg];
  return q === "m" || q === "d" ? r.toLowerCase() + (q === "d" ? "°" : "") : r;
}
export const tokName = (id, rel) => PITCHES[(rel + tokDeg(id)) % 12] + (tokQ(id) === "m" ? "m" : "");

export function findLoops(toks, lengths = [3, 4], minCount = 3) {
  const loops = new Map();
  for (const L of lengths) for (let j = 0; j + L <= toks.length; j++) {
    const w = toks.slice(j, j + L);
    if (new Set(w).size < L) continue;
    const rots = []; for (let k = 0; k < L; k++) rots.push(w.slice(k).concat(w.slice(0, k)));
    // canonical rotation = lexicographic minimum of the Python token strings
    const strOf = r => r.map(id => DEG[tokDeg(id)] + tokQ(id)).join("\u0001");
    const canon = rots.reduce((a, b) => strOf(a) <= strOf(b) ? a : b);
    const key = canon.join(",");
    const e = loops.get(key); if (e) e.count++; else loops.set(key, { loop: canon, count: 1, order: loops.size });
  }
  return [...loops.values()].filter(e => e.count >= minCount).sort((a, b) => b.count - a.count || a.order - b.order);
}

// ---------------------------------------------------------------- melody
export const collapse = ps => ps.filter((p, i) => i === 0 || ps[i - 1] !== p);
export const toIntervals = ps => ps.slice(1).map((p, i) => Math.max(-12, Math.min(12, p - ps[i])));

export class MelodyCorpus {
  constructor(json) {
    this.rows = json.map(([title, composer, collection, first, s]) => ({ title, composer, collection, first, s }));
    this.tokens = this.rows.map(r => Array.from(r.s, ch => ch.charCodeAt(0) - 65 - 12));
    this.N = this.rows.length;
    this.model = new Trigram(this.tokens.map(t => t.map(x => x + 12)), 25);
    this.nmin = 5;
  }
  pitches(i) { const out = [this.rows[i].first]; for (const d of this.tokens[i]) out.push(out[out.length - 1] + d); return out; }
  surprisal(toks) { return this.model.surprisal(toks.map(x => x + 12)); }

  /** Batch version of MelodyIndex.match: queries is an array of interval arrays. */
  matchMany(queries, { top = 5, maxPost = 3000 } = {}) {
    const n = this.nmin, B = 32, key = (t, j) => { let k = 0; for (let i = 0; i < n; i++) k = k * B + (t[j + i] + 12); return k; };
    const grams = new Map();      // key -> {tunes:[], uses:[[q, count]]}
    queries.forEach((t, q) => {
      for (let j = 0; j + n <= t.length; j++) {
        const k = key(t, j); let e = grams.get(k);
        if (!e) { e = { tunes: [], uses: new Map() }; grams.set(k, e); }
        e.uses.set(q, (e.uses.get(q) || 0) + 1);
      }
    });
    for (let s = 0; s < this.N; s++) {
      const t = this.tokens[s], seen = new Set();
      for (let j = 0; j + n <= t.length; j++) {
        const k = key(t, j), e = grams.get(k);
        if (e && !seen.has(k)) { seen.add(k); e.tunes.push(s); }
      }
    }
    const cands = queries.map(() => new Map());
    for (const e of grams.values()) {
      const df = e.tunes.length;
      if (!df || df > maxPost) continue;
      const w = Math.log(this.N / df);
      for (const [q, cnt] of e.uses) { const c = cands[q]; for (const s of e.tunes) c.set(s, (c.get(s) || 0) + w * cnt); }
    }
    return queries.map((toks, q) => {
      const order = [...cands[q].entries()].sort((a, b) => b[1] - a[1]).slice(0, top * 20);
      const res = [];
      for (const [i] of order) {
        const ms = maximalMatches(toks, this.tokens[i], n);
        if (!ms.length) continue;
        const sc = ms.map(([a, b, L]) => [this.surprisal(toks.slice(a, a + L)), a, b, L]).sort((x, y) => y[0] - x[0]);
        res.push([sc[0][0], sc[0], i]);
      }
      res.sort((a, b) => b[0] - a[0]);
      const out = [], seen = new Set();
      for (const [bits, [, a, b, L], i] of res) {
        const r = this.rows[i], k = r.title.toLowerCase() + "|" + r.collection;
        if (seen.has(k)) continue; seen.add(k);
        out.push({ bits: Math.round(bits * 10) / 10, notes: L + 1, q_start: a, c_start: b, intervals: toks.slice(a, a + L),
                   title: r.title, composer: r.composer, collection: r.collection, idx: i });
        if (out.length >= top) break;
      }
      return out;
    });
  }
}

export function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

/** Control queries: inverted, reversed and shuffled versions of each phrase. */
export function melodyNullQueries(phraseToks, nPerm = 3, seed = 0) {
  const rnd = mulberry32(seed), out = [];
  for (const t of phraseToks) {
    out.push(t.map(x => -x), t.slice().reverse());
    for (let k = 0; k < nPerm; k++) { const s = t.slice(); for (let i = s.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [s[i], s[j]] = [s[j], s[i]]; } out.push(s); }
  }
  return out;
}
