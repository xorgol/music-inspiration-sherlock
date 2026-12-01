// Feature extraction, ported from sherlock/audio_features.py, melody.py, rhythm.py, structure.py.
// All analysis signals are mono 22050 Hz Float32Arrays.
import { stftMag, median, percentile, medianFilter } from "./dsp.js";

export const SR = 22050;
const HOP = 512, NFFT = 4096;
export const PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const midiOf = f => 69 + 12 * Math.log2(f / 440);

// ---------------------------------------------------------------- main spectral pass
/** One STFT pass computing onset envelope, rhythm band envelopes, chroma and bass chroma. */
export function spectralPass(y, onProgress) {
  const half = NFFT / 2, binHz = SR / NFFT;
  // log-spaced bands for the onset envelope (mel-like)
  const NB = 96, fLo = 30, fHi = 11000, bandOf = new Int16Array(half + 1).fill(-1);
  for (let k = 1; k <= half; k++) {
    const f = k * binHz;
    if (f >= fLo && f < fHi) bandOf[k] = Math.floor(NB * Math.log(f / fLo) / Math.log(fHi / fLo));
  }
  // pitch spectrum (CQT-like): per-semitone max magnitude, MIDI 24..107
  const M0 = 24, M1 = 107, NM = M1 - M0 + 1, noteLo = new Int16Array(NM), noteHi = new Int16Array(NM);
  for (let i = 0; i < NM; i++) {
    const m = M0 + i, fl = 440 * 2 ** ((m - 69.5) / 12), fh = 440 * 2 ** ((m - 68.5) / 12);
    noteLo[i] = Math.max(1, Math.round(fl / binHz)); noteHi[i] = Math.min(half, Math.max(noteLo[i], Math.round(fh / binHz)));
  }
  const P = new Float64Array(NM), Pw = new Float64Array(NM);
  const rng = (lo, hi) => [Math.ceil(lo / binHz), Math.floor(hi / binHz)];
  const KICK = rng(30, 150), SNARE = rng(1500, 5000), HAT = rng(7000, 11000);

  const nFrames = 1 + Math.floor(y.length / HOP);
  const bands = new Float32Array(nFrames * NB);
  const chroma = new Float32Array(nFrames * 12), bass = new Float32Array(nFrames * 12);
  const kick = new Float32Array(nFrames), snare = new Float32Array(nFrames), hat = new Float32Array(nFrames);
  const bandSum = (m, [a, b]) => { let s = 0; for (let k = a; k <= b; k++) s += m[k]; return s / (b - a + 1); };
  const every = Math.max(1, Math.floor(nFrames / 50));
  stftMag(y, NFFT, HOP, (t, m) => {
    if (t >= nFrames) return;
    const bo = t * NB, co = t * 12;
    for (let k = 1; k <= half; k++) {
      const v = m[k];
      const b = bandOf[k]; if (b >= 0) bands[bo + b] += v * v;
    }
    // tonal peaks: log-compressed pitch spectrum minus its local (±1 octave) average
    let pm = 1e-12;
    for (let i = 0; i < NM; i++) { let x = 0; for (let k = noteLo[i]; k <= noteHi[i]; k++) if (m[k] > x) x = m[k]; P[i] = x; if (x > pm) pm = x; }
    for (let i = 0; i < NM; i++) P[i] = Math.log1p(1000 * P[i] / pm);
    for (let i = 0; i < NM; i++) {
      let s = 0, c = 0; for (let j = Math.max(0, i - 12); j <= Math.min(NM - 1, i + 12); j++) { s += P[j]; c++; }
      Pw[i] = Math.max(0, P[i] - s / c);
    }
    for (let i = 0; i < NM; i++) {
      const midi = M0 + i, pc = midi % 12;
      if (midi >= 40 && midi <= 96) chroma[co + pc] += Pw[i];
      if (midi >= 28 && midi <= 55) bass[co + pc] += Pw[i];
    }
    kick[t] = bandSum(m, KICK); snare[t] = bandSum(m, SNARE); hat[t] = bandSum(m, HAT);
    if (t % every === 0) onProgress?.(t / nFrames);
  });
  // onset envelope: positive log-band flux (librosa-like, ref = global max, top_db 80)
  let mx = 0; for (let i = 0; i < bands.length; i++) mx = Math.max(mx, bands[i]);
  const db = new Float32Array(bands.length);
  for (let i = 0; i < bands.length; i++) db[i] = Math.max(-80, 10 * Math.log10(Math.max(bands[i], 1e-10) / mx));
  const onset = new Float32Array(nFrames);
  for (let t = 1; t < nFrames; t++) {
    let s = 0;
    for (let b = 0; b < NB; b++) s += Math.max(0, db[t * NB + b] - db[(t - 1) * NB + b]);
    onset[t] = s / NB;
  }
  // per-frame max-normalised chroma (like chroma_cqt's norm=inf)
  for (const C of [chroma, bass]) for (let t = 0; t < nFrames; t++) {
    let m = 0; for (let p = 0; p < 12; p++) m = Math.max(m, C[t * 12 + p]);
    if (m > 0) for (let p = 0; p < 12; p++) C[t * 12 + p] /= m;
  }
  const flux = (e) => {
    const out = new Float32Array(e.length); let m = 0;
    for (const v of e) m = Math.max(m, v);
    const d = Array.from(e, v => Math.max(-80, 20 * Math.log10(Math.max(v, 1e-9) / m)));
    for (let t = 1; t < e.length; t++) out[t] = Math.max(0, d[t] - d[t - 1]);
    return out;
  };
  return { nFrames, onset, chroma, bass, env: { kick: flux(kick), snare: flux(snare), hat: flux(hat) } };
}

const fTime = t => t * HOP / SR;

// ---------------------------------------------------------------- tempo & beats (librosa-style)
export function tempoEstimate(onset, startBpm = 120) {
  const win = 384, n = onset.length;
  const ac = new Float64Array(win);
  // mean windowed autocorrelation (tempogram averaged over time)
  for (let s = 0; s + win <= n; s += win >> 1) {
    let norm = 0;
    for (let i = 0; i < win; i++) norm += onset[s + i] * onset[s + i];
    if (!norm) continue;
    for (let lag = 1; lag < win; lag++) {
      let a = 0;
      for (let i = 0; i + lag < win; i++) a += onset[s + i] * onset[s + i + lag];
      ac[lag] += a / norm;
    }
  }
  let best = -Infinity, bestBpm = startBpm;
  const peaks = [];
  for (let lag = 2; lag < win; lag++) {
    const bpm = 60 * SR / (HOP * lag);
    if (bpm > 320 || bpm < 30) continue;
    const prior = -0.5 * ((Math.log2(bpm) - Math.log2(startBpm)) / 1.0) ** 2;
    const score = Math.log1p(1e6 * Math.max(0, ac[lag])) + prior;
    if (score > best) { best = score; bestBpm = bpm; }
    if (ac[lag] > ac[lag - 1] && ac[lag] >= (ac[lag + 1] ?? 0)) peaks.push([ac[lag], bpm]);
  }
  peaks.sort((a, b) => b[0] - a[0]);
  return { tempo: bestBpm, peaks: peaks.slice(0, 4).map(p => Math.round(p[1] * 10) / 10) };
}

export function beatTrack(onset, tempo, tightness = 100) {
  const n = onset.length;
  let mean = 0; for (const v of onset) mean += v; mean /= n;
  let sd = 0; for (const v of onset) sd += (v - mean) ** 2; sd = Math.sqrt(sd / (n - 1)) || 1;
  const period = Math.round(60 * SR / HOP / tempo);
  // local score: onset convolved with a gaussian of width ~ period
  const gw = []; for (let k = -period; k <= period; k++) gw.push(Math.exp(-0.5 * (k * 32 / period) ** 2));
  const local = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = -period; k <= period; k++) { const j = i + k; if (j >= 0 && j < n) s += gw[k + period] * onset[j] / sd; }
    local[i] = s;
  }
  const lo = -2 * period, hi = -Math.round(period / 2);
  const txwt = []; for (let w = lo; w <= hi; w++) txwt.push(-tightness * Math.log(-w / period) ** 2);
  const cum = new Float64Array(n), back = new Int32Array(n).fill(-1);
  const thresh = 0.01 * Math.max(...local);
  let first = true;
  for (let i = 0; i < n; i++) {
    let bestV = -Infinity, bestJ = -1;
    for (let w = lo, k = 0; w <= hi; w++, k++) {
      const j = i + w; if (j < 0) continue;
      const v = cum[j] + txwt[k];
      if (v > bestV) { bestV = v; bestJ = j; }
    }
    cum[i] = local[i] + (bestJ >= 0 ? bestV : 0);
    if (first && local[i] < thresh) back[i] = -1; else { back[i] = bestJ; first = false; }
  }
  // last beat: last local max of cum above half the median of maxima
  const maxima = [];
  for (let i = 1; i < n - 1; i++) if (cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]) maxima.push(i);
  const medMax = median(maxima.map(i => cum[i]));
  let last = maxima.filter(i => cum[i] >= 0.5 * medMax).pop() ?? n - 1;
  const beats = [];
  while (last >= 0) { beats.push(last); last = back[last]; }
  beats.reverse();
  // trim weak leading/trailing beats
  const sm = beats.map(b => local[b]);
  const rms = Math.sqrt(sm.reduce((a, v) => a + v * v, 0) / Math.max(1, sm.length));
  let a = 0, z = beats.length;
  while (a < z && local[beats[a]] < 0.5 * rms) a++;
  while (z > a && local[beats[z - 1]] < 0.5 * rms) z--;
  return beats.slice(a, z);
}

// ---------------------------------------------------------------- harmony
const QUAL = { maj: [0, 4, 7], min: [0, 3, 7], "7": [0, 4, 7, 10], min7: [0, 3, 7, 10] };
const KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function corr(a, b) {
  const n = a.length, ma = a.reduce((x, y) => x + y) / n, mb = b.reduce((x, y) => x + y) / n;
  let s = 0, sa = 0, sb = 0;
  for (let i = 0; i < n; i++) { s += (a[i] - ma) * (b[i] - mb); sa += (a[i] - ma) ** 2; sb += (b[i] - mb) ** 2; }
  return s / Math.sqrt(sa * sb || 1);
}

export function estimateKey(chromaMean) {
  const scores = []; let best = [0, "maj", -2];
  for (const [mode, prof] of [["maj", KK_MAJ], ["min", KK_MIN]]) for (let t = 0; t < 12; t++) {
    const rolled = prof.map((_, i) => prof[(i - t + 12) % 12]);
    const r = corr(chromaMean, rolled); scores.push(r);
    if (r > best[2]) best = [t, mode, r];
  }
  scores.sort((a, b) => b - a);
  return { tonic: best[0], mode: best[1], confidence: scores[0] - scores[1] };
}

function templates() {
  const labels = [], T = [];
  for (const q of ["maj", "min", "7", "min7"]) for (let r = 0; r < 12; r++) {
    const v = new Array(12).fill(0);
    QUAL[q].forEach((iv, k) => v[(r + iv) % 12] = k < 3 ? 1 : 0.6);
    v[r] += 0.3; labels.push([r, q]); T.push(v);
  }
  labels.push([-1, "N"]); T.push(new Array(12).fill(0.3));
  return { labels, T: T.map(v => { const n = Math.hypot(...v); return v.map(x => x / n); }) };
}

function syncMedian(C, nFrames, beats) {
  const bounds = [0, ...beats.filter(b => b > 0 && b < nFrames), nFrames];
  const out = [];
  for (let s = 0; s + 1 < bounds.length; s++) {
    const a = bounds[s], b = Math.max(bounds[s + 1], a + 1), col = new Array(12);
    for (let p = 0; p < 12; p++) { const vals = []; for (let t = a; t < b && t < nFrames; t++) vals.push(C[t * 12 + p]); col[p] = median(vals); }
    out.push(col);
  }
  return out;
}

export function recogniseChords(sp, beats, selfProb = 0.75) {
  const { labels, T } = templates();
  const Cs = syncMedian(sp.chroma, sp.nFrames, beats), Cb = syncMedian(sp.bass, sp.nFrames, beats);
  const n = labels.length, S = Cs.length;
  const energy = Cs.map(c => c.reduce((a, b) => a + b, 0)), e5 = percentile(energy, 5);
  const logp = [];
  for (let s = 0; s < S; s++) {
    const x = Cs[s], nx = Math.hypot(...x) + 1e-9, xb = Cb[s], mb = Math.max(...xb) + 1e-9;
    const sim = T.map((t, i) => {
      if (labels[i][0] < 0) return 0.55 + 0.4 * (energy[s] < e5 ? 1 : 0);
      let d = 0; for (let p = 0; p < 12; p++) d += t[p] * x[p] / nx;
      return d + 0.15 * xb[labels[i][0]] / mb;
    });
    const m = Math.max(...sim), ex = sim.map(v => Math.exp(12 * (v - m))), z = ex.reduce((a, b) => a + b);
    logp.push(ex.map(v => Math.log(v / z + 1e-300)));
  }
  // Viterbi
  const lSelf = Math.log(selfProb), lOther = Math.log((1 - selfProb) / (n - 1));
  let prev = logp[0].map(v => v - Math.log(n));
  const bp = [];
  for (let s = 1; s < S; s++) {
    let bestPrev = -Infinity, bestIdx = 0;
    for (let j = 0; j < n; j++) if (prev[j] > bestPrev) { bestPrev = prev[j]; bestIdx = j; }
    const cur = new Array(n), b = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      const stay = prev[i] + lSelf, move = bestPrev + lOther;
      if (stay >= move || bestIdx === i) { cur[i] = stay + logp[s][i]; b[i] = i; }
      else { cur[i] = move + logp[s][i]; b[i] = bestIdx; }
    }
    bp.push(b); prev = cur;
  }
  let idx = prev.indexOf(Math.max(...prev));
  const path = [idx];
  for (let s = S - 2; s >= 0; s--) { idx = bp[s][idx]; path.push(idx); }
  path.reverse();
  return path.map(i => labels[i]);
}

export const chordName = (r, q) => r < 0 ? "N" : PITCHES[r] + ({ maj: "", min: "m", "7": "7", min7: "m7" }[q] ?? q);

export function chordEvents(beatLabels, beatTimes, duration) {
  const starts = [0, ...beatTimes].slice(0, beatLabels.length), ends = [...starts.slice(1), duration];
  const ev = [];
  beatLabels.forEach(([r, q], i) => {
    const last = ev[ev.length - 1];
    if (last && last.root === r && last.quality === q) { last.end = ends[i]; last.beats++; }
    else ev.push({ start: starts[i], end: ends[i], root: r, quality: q, label: chordName(r, q), beats: 1 });
  });
  return ev;
}

// ---------------------------------------------------------------- melody (vocal stem)
export function vocalNotes(v, onProgress) {
  const hop = 256, nfft = 4096, half = nfft / 2, binHz = SR / nfft, BPO = 36, NB = BPO * 5;
  const fmin = 440 * 2 ** ((40 - 69) / 12);       // E2
  const cand = [];
  for (let i = 0; i < NB; i++) {
    const f = fmin * 2 ** (i / BPO);
    const lo = Math.max(1, Math.floor(f * 2 ** (-1 / 72) / binHz)), hi = Math.min(half, Math.max(lo, Math.ceil(f * 2 ** (1 / 72) / binHz)));
    cand.push([lo, hi]);
  }
  const nFrames = 1 + Math.floor(v.length / hop);
  const M = new Float32Array(nFrames * NB);
  const rms = new Float32Array(nFrames);
  for (let t = 0; t < nFrames; t++) {          // rms, frame 2048 centred
    let s = 0, c = 0;
    for (let i = t * hop - 1024; i < t * hop + 1024; i++) if (i >= 0 && i < v.length) { s += v[i] * v[i]; c++; }
    rms[t] = Math.sqrt(s / 2048);
  }
  const every = Math.max(1, Math.floor(nFrames / 40));
  stftMag(v, nfft, hop, (t, m) => {
    if (t >= nFrames) return;
    for (let i = 0; i < NB; i++) { const [lo, hi] = cand[i]; let x = 0; for (let k = lo; k <= hi; k++) x = Math.max(x, m[k]); M[t * NB + i] = x; }
    if (t % every === 0) onProgress?.(t / nFrames);
  });
  let mx = 0; for (const x of M) mx = Math.max(mx, x);
  for (let i = 0; i < M.length; i++) M[i] = Math.max(20 * Math.log10(Math.max(M[i], 1e-12) / mx) + 60, 0);
  const H = [1, 2, 3, 4, 5], W = [1, 0.8, 0.64, 0.51, 0.41], shifts = H.map(h => Math.round(BPO * Math.log2(h)));
  const f0 = new Float32Array(nFrames), contrast = new Float32Array(nFrames), sal = new Float32Array(NB);
  for (let t = 0; t < nFrames; t++) {
    sal.fill(0);
    for (let i = 0; i < NB; i++) for (let h = 0; h < 5; h++) { const j = i + shifts[h]; if (j < NB) sal[i] += W[h] * M[t * NB + j]; }
    // melody band E2..C6 = whole candidate range here
    let bi = 0; for (let i = 1; i < NB; i++) if (sal[i] > sal[bi]) bi = i;
    f0[t] = fmin * 2 ** (bi / BPO);
    contrast[t] = sal[bi] - median(sal);
  }
  const thr = percentile(contrast, 35), rthr = percentile(rms, 40);
  const voiced = Array.from(contrast, (c, t) => c > thr && rms[t] > rthr);
  return f0ToNotes(f0, voiced, hop);
}

function f0ToNotes(f0, voiced, hop, minDur = 0.12) {
  const n = f0.length, midi = new Float64Array(n);
  for (let t = 0; t < n; t++) midi[t] = voiced[t] ? midiOf(f0[t]) : 0;
  const m = medianFilter(midi, 9);
  const time = t => t * hop / SR, notes = [];
  let cur = null, start = 0;
  for (let t = 0; t <= n; t++) {
    const p = t < n && voiced[t] ? Math.round(m[t]) : null;
    if (p !== cur) {
      if (cur !== null) notes.push([time(start), time(t), cur]);
      cur = p; start = t;
    }
  }
  const kept = notes.filter(([a, b]) => b - a >= minDur);
  const merged = [];
  for (const nt of kept) {
    const last = merged[merged.length - 1];
    if (last && last[2] === nt[2] && nt[0] - last[1] < 0.08) last[1] = nt[1];
    else merged.push([...nt]);
  }
  return fixOctaves(merged.map(([s, e, p]) => ({ start: s, end: e, pitch: p })));
}

export function fixOctaves(notes, maxLeap = 9) {
  for (let k = 1; k < notes.length; k++) {
    const d = notes[k].pitch - notes[k - 1].pitch;
    if (Math.abs(d) > maxLeap) for (const s of [-12, 12, -24, 24]) if (Math.abs(notes[k].pitch + s - notes[k - 1].pitch) <= maxLeap) { notes[k].pitch += s; break; }
  }
  return notes;
}

export function phrases(notes, maxGap = 0.6, minNotes = 6) {
  const out = []; let cur = notes.length ? [notes[0]] : [];
  for (let k = 1; k < notes.length; k++) {
    if (notes[k].start - notes[k - 1].end > maxGap) { if (cur.length >= minNotes) out.push(cur); cur = [notes[k]]; }
    else cur.push(notes[k]);
  }
  if (cur.length >= minNotes) out.push(cur);
  return out;
}

// ---------------------------------------------------------------- rhythm
const TPL = (beats, kick, snare) => { const n = beats * 4, k = new Array(n).fill(0), s = new Array(n).fill(0); kick.forEach(i => k[i] = 1); snare.forEach(i => s[i] = 1); return [beats, k, s]; };
const TEMPLATES = {
  "waltz (oom-pah-pah, 3/4)": TPL(3, [0], [4, 8]),
  "rock/pop ballad in 3/4 (kick 1, snare 3)": TPL(3, [0], [8]),
  "folk-rock 3/4 (kick 1, snare 2 & 3)": TPL(3, [0, 6], [4, 8]),
  "slow 6/8 / 12/8 ballad (kick 1, snare 4)": TPL(6, [0], [12]),
  "6/8 'Celtic' / Irish-jig rock (kick 1&4, snare 4)": TPL(6, [0, 12], [12]),
  "Mediterranean / tarantella 6/8 (kick 1,4 snare 3,6)": TPL(6, [0, 12], [8, 20]),
  "rock backbeat 4/4": TPL(4, [0, 8], [4, 12]),
  "four-on-the-floor 4/4": TPL(4, [0, 4, 8, 12], [4, 12]),
};

export function rhythm(sp, beats, chords, tempo, tempoPeaks) {
  const beatTimes = beats.map(fTime);
  const changes = [], durs = {};
  for (const c of chords) if (c.root >= 0 && c.beats >= 2) {
    let bi = 0, bd = Infinity; beatTimes.forEach((t, i) => { const d = Math.abs(t - c.start); if (d < bd) { bd = d; bi = i; } });
    changes.push(bi); durs[c.beats] = (durs[c.beats] || 0) + 1;
  }
  let best = null;
  for (const m of [2, 3, 4]) {
    const ph = {}; changes.forEach(b => ph[b % m] = (ph[b % m] || 0) + 1);
    const [phase, cnt] = Object.entries(ph).sort((a, b) => b[1] - a[1])[0] || [0, 0];
    const lift = cnt / Math.max(1, changes.length) * m;
    if (!best || lift > best[2] + 0.15) best = [m, +phase, lift];
  }
  const [meter, phase, lift] = best;
  const profile = (cycle) => {
    const out = {};
    for (const [name, e] of Object.entries(sp.env)) {
      const prof = new Array(cycle * 4).fill(0); let cnt = 0;
      for (let s = phase; s + cycle < beats.length; s += cycle) {
        for (let b = 0; b < cycle; b++) for (let q = 0; q < 4; q++) {
          const fr = Math.round(beats[s + b] + (beats[s + b + 1] - beats[s + b]) * q / 4);
          let v = 0; for (let k = fr - 1; k <= fr + 1; k++) if (k >= 0 && k < e.length) v = Math.max(v, e[k]);
          prof[b * 4 + q] += v;
        }
        cnt++;
      }
      const mx = Math.max(...prof) || 1;
      out[name] = prof.map(v => Math.round(v / mx * 100) / 100);
    }
    return out;
  };
  const p2 = profile(2 * meter);
  const corrv = (a, b) => corr(a, b);
  const roll = (a, s) => a.map((_, i) => a[(i - s + a.length) % a.length]);
  const groove = [];
  for (const [name, [bpb, tk, ts]] of Object.entries(TEMPLATES)) {
    const bpbHere = 2 * meter;
    if (bpb % bpbHere && bpbHere % bpb) continue;
    const reps = Math.max(1, bpb / bpbHere);
    const kk = Array.from({ length: reps }, () => p2.kick).flat().slice(0, tk.length);
    const ss = Array.from({ length: reps }, () => p2.snare).flat().slice(0, ts.length);
    if (kk.length < tk.length) continue;
    const sc = Math.max(...[-1, 0, 1].map(sh => 0.5 * corrv(roll(kk, sh), tk) + 0.5 * corrv(roll(ss, sh), ts)));
    groove.push([Math.round(sc * 1000) / 1000, name]);
  }
  groove.sort((a, b) => b[0] - a[0]);
  // swing: where the strongest off-beat onset falls inside each beat
  const pos = [], o = sp.onset, o70 = percentile(o, 70);
  for (let i = 0; i + 1 < beats.length; i++) {
    const a = beats[i], b = beats[i + 1], lo = Math.ceil(a + 0.3 * (b - a)), hi = Math.floor(a + 0.8 * (b - a));
    if (hi - lo < 3) continue;
    let bi = lo; for (let k = lo; k < hi; k++) if (o[k] > o[bi]) bi = k;
    if (o[bi] < o70) continue;
    pos.push((bi - a) / (b - a));
  }
  return {
    beat_tempo: Math.round(tempo * 10) / 10, tempogram_peaks: tempoPeaks,
    chord_duration_beats: durs, meter_from_harmonic_rhythm: meter, meter_phase: phase,
    meter_lift_over_chance: Math.round(lift * 100) / 100, two_bar_profiles: p2,
    swing_ratio: pos.length ? Math.round(median(pos) * 1000) / 1000 : null, groove_templates: groove,
  };
}

// ---------------------------------------------------------------- structure
export function vocalBlocks(voc, inst, duration, thrDb = -12, minGap = 2.5, minLen = 6) {
  const hop = SR >> 2, fl = SR, n = Math.floor(voc.length / hop) + 1, act = [];
  for (let t = 0; t < n; t++) {
    let a = 0, b = 0;
    for (let i = t * hop - fl / 2; i < t * hop + fl / 2; i++) if (i >= 0 && i < voc.length) { a += voc[i] ** 2; b += inst[i] ** 2; }
    act.push(20 * Math.log10((Math.sqrt(a / fl) + 1e-6) / (Math.sqrt(b / fl) + 1e-6)) > thrDb);
  }
  const runs = []; let st = null;
  act.forEach((x, t) => { const tm = t * hop / SR; if (x && st === null) st = tm; if (!x && st !== null) { runs.push([st, tm]); st = null; } });
  if (st !== null) runs.push([st, (n - 1) * hop / SR]);
  const merged = [];
  for (const r of runs) { const l = merged[merged.length - 1]; if (l && r[0] - l[1] < minGap) l[1] = r[1]; else merged.push([...r]); }
  const blocks = []; let cur = 0;
  for (const [a, b] of merged.filter(r => r[1] - r[0] >= minLen)) {
    if (a - cur > 1) blocks.push({ start: +cur.toFixed(1), end: +a.toFixed(1), kind: "instrumental" });
    blocks.push({ start: +a.toFixed(1), end: +b.toFixed(1), kind: "vocal" }); cur = b;
  }
  if (duration - cur > 1) blocks.push({ start: +cur.toFixed(1), end: +duration.toFixed(1), kind: "instrumental" });
  return blocks;
}

export function splitLong(blocks, chords, maxLen = 50) {
  const starts = chords.filter(c => c.beats >= 2).map(c => c.start).sort((a, b) => a - b), out = [];
  for (const b of blocks) {
    const L = b.end - b.start, n = Math.ceil(L / maxLen);
    if (n <= 1 || !starts.length) { out.push(b); continue; }
    const cuts = [b.start];
    for (let k = 1; k < n; k++) { const tg = b.start + k * L / n; cuts.push(+starts.reduce((p, s) => Math.abs(s - tg) < Math.abs(p - tg) ? s : p).toFixed(1)); }
    cuts.push(b.end);
    for (let i = 0; i + 1 < cuts.length; i++) out.push({ start: cuts[i], end: cuts[i + 1], kind: b.kind });
  }
  return out;
}

function editDist(a, b) {
  const n = a.length, m = b.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Float64Array(m + 1); r[0] = i; return r; });
  for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) {
    const sub = a[i - 1] === b[j - 1] ? 0 : Math.abs(a[i - 1] - b[j - 1]) <= 1 ? 1 : 1.5;
    D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + sub);
  }
  return D[n][m] / Math.max(n, m);
}

export function recurringPhrases(phraseList, itv, thr = 0.45, minOcc = 2) {
  const toks = phraseList.map(itv), clusters = [];
  toks.forEach((t, k) => {
    if (t.length < 4) return;
    const c = clusters.find(c => editDist(t, toks[c[0]]) < thr);
    if (c) c.push(k); else clusters.push([k]);
  });
  const out = clusters.filter(c => c.length >= minOcc).map(c => {
    const p0 = phraseList[c[0]];
    return {
      times: c.map(k => +phraseList[k][0].start.toFixed(1)),
      spans: c.map(k => [+phraseList[k][0].start.toFixed(2), +phraseList[k][phraseList[k].length - 1].end.toFixed(2)]),
      pitches: p0.map(n => n.pitch),
      notes: p0.map(n => [+(n.start - p0[0].start).toFixed(3), +(n.end - n.start).toFixed(3), n.pitch]),
    };
  });
  out.sort((a, b) => b.times.length - a.times.length || a.times[0] - b.times[0]);
  out.forEach((c, j) => c.label = `M${j + 1}`);
  return out;
}

export function peaks(y, n = 2400) {
  const hop = Math.ceil(y.length / n), out = [];
  let mx = 1e-9; for (const v of y) mx = Math.max(mx, Math.abs(v));
  for (let i = 0; i < n; i++) {
    let lo = 0, hi = 0;
    for (let k = i * hop; k < Math.min(y.length, (i + 1) * hop); k++) { if (y[k] < lo) lo = y[k]; if (y[k] > hi) hi = y[k]; }
    out.push([+(lo / mx).toFixed(3), +(hi / mx).toFixed(3)]);
  }
  return out;
}

export { fTime };
