// Instrument separation and transcription in the browser. Mirrors sherlock/separate.py
// (separate_instruments) and sherlock/instruments.py.
//
// Separation: Demucs v4 "htdemucs_6s" (MIT) as a single-file ONNX export with the STFT inside the
// graph (kramp/htdemucs-6s-webgpu-onnx). The overlap-add streams: once a stretch of the song is
// final it goes straight into 16-bit WAV buffers, so a 6-minute song never holds all six stems
// as Float32 at once.
//
// Pitched stems: basic-pitch (Spotify, Apache-2.0). The windowing and the note decoding below are
// ports of basic_pitch/inference.py and basic_pitch/note_creation.py (output_to_notes_polyphonic,
// get_infered_onsets, model_frames_to_time) with the same default thresholds.
//
// Drums: onset peaks in three bands of the drum stem -> GM kick 36, snare 38, closed hi-hat 42.
import { resample, stftMag } from "./dsp.js";

export const SOURCES = ["drums", "bass", "other", "vocals", "guitar", "piano"];
const SEG = 343980, STRIDE = Math.floor(0.75 * SEG);

function wavHeader(v, n, sr) {
  const str = (o, x) => { for (let i = 0; i < x.length; i++) v.setUint8(o + i, x.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 4, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 4, true);
  v.setUint16(32, 4, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, n * 4, true);
}

/** L, R: Float32Array at 44.1 kHz. nStems 6: drums, bass, guitar, piano, other; 4: guitar and piano
 *  folded into other. Returns {name: ArrayBuffer (16-bit stereo WAV)}, or null if stopped. */
export async function separateInstruments(ort, session, L, R, nStems, onProgress, shouldStop = () => false) {
  const n = L.length, name = session.inputNames[0], outName = session.outputNames[0];
  let mean = 0; for (let i = 0; i < n; i++) mean += L[i] + R[i]; mean /= 2 * n;
  let vr = 0; for (let i = 0; i < n; i++) { const m = (L[i] + R[i]) / 2 - mean; vr += m * m; }
  const std = Math.sqrt(vr / n) + 1e-8;                       // demucs.separate normalisation
  const keep = nStems === 6 ? ["drums", "bass", "guitar", "piano", "other"] : ["drums", "bass", "other"];
  const groups = keep.map(k => nStems === 4 && k === "other" ? [2, 4, 5] : [SOURCES.indexOf(k)]);
  const out = keep.map(() => { const b = new ArrayBuffer(44 + n * 4); wavHeader(new DataView(b), n, 44100); return b; });
  const outV = out.map(b => new Int16Array(b, 44));
  const w = new Float32Array(SEG);
  for (let i = 0; i < SEG; i++) w[i] = (i < SEG / 2 ? i + 1 : SEG - i) / Math.ceil(SEG / 2);
  const P = keep.map(() => [new Float32Array(SEG), new Float32Array(SEG)]), W = new Float32Array(SEG);
  const input = new Float32Array(2 * SEG);
  const nChunks = Math.ceil(n / STRIDE), t0 = performance.now();
  const q = x => Math.max(-32768, Math.min(32767, Math.round(x * 32767)));
  const flush = (base, count) => {                            // write [base, base+count) and shift the window
    for (let s = 0; s < keep.length; s++) {
      const v = outV[s], g = groups[s].length * mean / 6;
      for (let i = 0; i < count && base + i < n; i++) {
        const k = 2 * (base + i), ws = W[i] || 1;
        v[k] = q(P[s][0][i] / ws * std + g); v[k + 1] = q(P[s][1][i] / ws * std + g);
      }
      for (const ch of P[s]) { ch.copyWithin(0, count); ch.fill(0, SEG - count); }
    }
    W.copyWithin(0, count); W.fill(0, SEG - count);
  };
  for (let c = 0, off = 0; off < n; c++, off += STRIDE) {
    await new Promise(r => setTimeout(r, 0));
    if (shouldStop()) return null;
    const len = Math.min(SEG, n - off);
    input.fill(0);
    for (let i = 0; i < len; i++) { input[i] = (L[off + i] - mean) / std; input[SEG + i] = (R[off + i] - mean) / std; }
    const res = await session.run({ [name]: new ort.Tensor("float32", input, [1, 2, SEG]) });
    const y = res[outName].data;
    for (let s = 0; s < keep.length; s++) for (let ch = 0; ch < 2; ch++) {
      const acc = P[s][ch];
      for (const src of groups[s]) { const o = (src * 2 + ch) * SEG; for (let i = 0; i < len; i++) acc[i] += y[o + i] * w[i]; }
    }
    for (let i = 0; i < len; i++) W[i] += w[i];
    res[outName].dispose?.();
    flush(off, off + STRIDE < n ? STRIDE : len);
    const el = (performance.now() - t0) / 1000, eta = el / (c + 1) * (nChunks - c - 1);
    onProgress?.((c + 1) / nChunks, `chunk ${c + 1}/${nChunks}, ~${Math.ceil(eta)} s left`);
  }
  return Object.fromEntries(keep.map((k, s) => [k, out[s]]));
}

/** 16-bit stereo WAV (44.1 kHz) -> mono Float32 at 22050 Hz */
export function wavToMono22k(buf) {
  const v = new Int16Array(buf, 44), n = v.length >> 1, m = new Float32Array(n);
  for (let i = 0; i < n; i++) m[i] = (v[2 * i] + v[2 * i + 1]) / 65536;
  return resample(m, 44100, 22050);
}

// ---------------------------------------------------------------------------------------------
// basic-pitch
const BP = { SR: 22050, N: 43844, HOP: 256, FRAMES: 172, FPS: 86, OLAP: 30, MIDI0: 21, NB: 88 };
export const PITCH_RANGE = { bass: [30, 400], guitar: [70, 1400], piano: [null, null], other: [null, null] };

/** y: mono Float32 at 22050 Hz -> {note, onset} as Float32Array (frames x 88), nFrames */
export async function basicPitchActivations(ort, session, y, onProgress) {
  const olapLen = BP.OLAP * BP.HOP, hop = BP.N - olapLen, half = BP.OLAP / 2;
  const padded = new Float32Array(olapLen / 2 + y.length); padded.set(y, olapLen / 2);
  const nWin = Math.ceil(padded.length / hop), keepF = BP.FRAMES - BP.OLAP;
  const nOut = Math.floor(y.length * BP.FPS / BP.SR);
  const note = new Float32Array(nOut * BP.NB), onset = new Float32Array(nOut * BP.NB);
  const win = new Float32Array(BP.N), inName = session.inputNames[0];
  for (let k = 0; k < nWin; k++) {
    win.fill(0); win.set(padded.subarray(k * hop, k * hop + BP.N));
    const r = await session.run({ [inName]: new ort.Tensor("float32", win, [1, BP.N, 1]) });
    // output names as in basic_pitch.inference.Model: :1 = note frames, :2 = onsets
    const fr = r["StatefulPartitionedCall:1"].data, on = r["StatefulPartitionedCall:2"].data;
    for (let t = 0; t < keepF; t++) {
      const dst = k * keepF + t; if (dst >= nOut) break;
      note.set(fr.subarray((t + half) * BP.NB, (t + half + 1) * BP.NB), dst * BP.NB);
      onset.set(on.subarray((t + half) * BP.NB, (t + half + 1) * BP.NB), dst * BP.NB);
    }
    if (k % 8 === 0) { onProgress?.((k + 1) / nWin); await new Promise(r => setTimeout(r, 0)); }
  }
  return { note, onset, nFrames: nOut };
}

const frameTime = f => f * BP.HOP / BP.SR - Math.floor(f / BP.FRAMES) * ((BP.HOP / BP.SR) * (BP.FRAMES - BP.N / BP.HOP) + 0.0018);
const hzToIdx = hz => Math.round(12 * Math.log2(hz / 440) + 69 - BP.MIDI0);

/** Port of output_to_notes_polyphonic (onset 0.5, frame 0.3, min length 11 frames, infer onsets,
 *  melodia trick, energy_tol 11) -> [[start s, end s, midi, velocity]] */
export function decodeNotes({ note, onset, nFrames }, [minHz, maxHz] = [null, null],
                            { onsetThresh = 0.5, frameThresh = 0.3, minLen = 11, energyTol = 11 } = {}) {
  const NB = BP.NB, frames = Float32Array.from(note), on = Float32Array.from(onset);
  const lo = minHz ? hzToIdx(minHz) : 0, hi = maxHz ? hzToIdx(maxHz) : NB;
  for (let t = 0; t < nFrames; t++) for (let f = 0; f < NB; f++) if (f < lo || f >= hi) { frames[t * NB + f] = 0; on[t * NB + f] = 0; }
  // inferred onsets: min over 1- and 2-frame differences, rescaled to the onsets' max
  const diff = new Float32Array(nFrames * NB); let dMax = 0, oMax = 0;
  for (let i = 0; i < on.length; i++) if (on[i] > oMax) oMax = on[i];
  for (let t = 2; t < nFrames; t++) for (let f = 0; f < NB; f++) {
    const x = frames[t * NB + f], d = Math.max(0, Math.min(x - frames[(t - 1) * NB + f], x - frames[(t - 2) * NB + f]));
    diff[t * NB + f] = d; if (d > dMax) dMax = d;
  }
  for (let i = 0; i < on.length; i++) on[i] = Math.max(on[i], dMax ? oMax * diff[i] / dMax : 0);
  // onset peaks (strict local maxima in time), latest first
  const peaks = [];
  for (let t = 1; t < nFrames - 1; t++) for (let f = 0; f < NB; f++) {
    const v = on[t * NB + f];
    if (v >= onsetThresh && v > on[(t - 1) * NB + f] && v > on[(t + 1) * NB + f]) peaks.push([t, f]);
  }
  peaks.sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  const E = Float32Array.from(frames), notes = [];
  const mean = (a, b, f) => { let s = 0; for (let t = a; t < b; t++) s += frames[t * NB + f]; return s / Math.max(1, b - a); };
  const clear = (t, f) => { E[t * NB + f] = 0; if (f < NB - 1) E[t * NB + f + 1] = 0; if (f > 0) E[t * NB + f - 1] = 0; };
  for (const [t0, f] of peaks) {
    if (t0 >= nFrames - 1) continue;
    let i = t0 + 1, k = 0;
    while (i < nFrames - 1 && k < energyTol) { k = E[i * NB + f] < frameThresh ? k + 1 : 0; i++; }
    i -= k;
    if (i - t0 <= minLen) continue;
    for (let t = t0; t < i; t++) clear(t, f);
    notes.push([t0, i, f, mean(t0, i, f)]);
  }
  // melodia trick: grow notes from the strongest remaining cells. Cells only ever drop to zero, so
  // visiting them once in descending order is the same as repeated argmax, without the O(n^2) cost.
  const cand = [];
  for (let i = 0; i < E.length; i++) if (E[i] > frameThresh) cand.push(i);
  cand.sort((a, b) => E[b] - E[a]);
  for (const idx of cand) {
    if (E[idx] <= frameThresh) continue;
    const tm = Math.floor(idx / NB), f = idx % NB;
    E[idx] = 0;
    let i = tm + 1, k = 0;
    while (i < nFrames - 1 && k < energyTol) { k = E[i * NB + f] < frameThresh ? k + 1 : 0; clear(i, f); i++; }
    const iEnd = i - 1 - k;
    i = tm - 1; k = 0;
    while (i > 0 && k < energyTol) { k = E[i * NB + f] < frameThresh ? k + 1 : 0; clear(i, f); i--; }
    const iStart = i + 1 + k;
    if (iEnd - iStart <= minLen) continue;
    notes.push([iStart, iEnd, f, mean(iStart, iEnd, f)]);
  }
  return notes.map(([a, b, f, amp]) => [+frameTime(a).toFixed(3), +frameTime(b).toFixed(3), f + BP.MIDI0,
    Math.max(30, Math.min(127, Math.round(127 * amp)))]).sort((x, y) => x[0] - y[0] || x[2] - y[2]);
}

/** basic-pitch splits a held note wherever its onset detector fires again inside it, leaving
 *  same-pitch fragments that touch (gap 0 or one 12 ms frame). Join them; a note played again after
 *  a real gap stays separate. Mirrors instruments.join_repeats. */
export function joinRepeats(notes, gap = 0.015) {
  const out = [], last = new Map();
  for (const n of [...notes].sort((a, b) => a[0] - b[0] || a[2] - b[2])) {
    const j = last.get(n[2]);
    if (j !== undefined && n[0] - out[j][1] <= gap + 1e-9) { out[j][1] = Math.max(out[j][1], n[1]); out[j][3] = Math.max(out[j][3], n[3]); }
    else { last.set(n[2], out.length); out.push([...n]); }
  }
  return out;
}

/** Monophonic reduction for bass: where notes overlap keep the lowest one. */
export function lowestLine(notes) {
  const out = [];
  for (const n of [...notes].sort((a, b) => a[0] - b[0] || a[2] - b[2])) {
    const last = out[out.length - 1];
    if (last && n[0] < last[1] - 0.03) {
      if (n[2] < last[2]) { last[1] = n[0]; if (last[1] - last[0] < 0.05) out.pop(); }
      else continue;
    }
    out.push([...n]);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// drums
const DRUM_BANDS = [[36, 30, 150], [38, 1500, 5000], [42, 7000, 11000]];

/** y: mono drum stem at 22050 Hz -> [[time s, GM note, velocity]] */
export function drumOnsets(y, sr = 22050, nfft = 2048, hop = 256) {
  const binHz = sr / nfft, bands = DRUM_BANDS.map(([note, lo, hi]) => ({ note, lo, hi, e: [] }));
  stftMag(y, nfft, hop, (t, m) => {
    for (const b of bands) { let s = 0; for (let k = 0; k < m.length; k++) { const f = k * binHz; if (f >= b.lo && f < b.hi) s += m[k]; } b.e[t] = s; }
  });
  const hits = [];
  for (const b of bands) {
    const e = b.e, eMax = Math.max(...e), env = new Float32Array(e.length);
    for (let t = 1; t < e.length; t++) env[t] = e[t] > 0.02 * eMax ? Math.max(0, Math.log(e[t] + 1e-6) - Math.log(e[t - 1] + 1e-6)) : 0;
    for (const [t, v] of peaks(env, sr / hop)) hits.push([t, b.note, v]);
  }
  return hits.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

function peaks(env, fps, k = 1.5, minGap = 0.07, radius = 3) {
  let m = 0; for (const v of env) m += v; m /= env.length;
  let sd = 0; for (const v of env) sd += (v - m) ** 2; sd = Math.sqrt(sd / env.length);
  const thr = m + k * sd, above = [...env].filter(v => v > thr).sort((a, b) => a - b);
  const top = above.length ? above[Math.floor(0.95 * (above.length - 1))] : 1;
  const out = []; let last = -1e9;
  for (let t = 0; t < env.length; t++) {
    const v = env[t]; if (v < thr) continue;
    let isMax = true; for (let j = Math.max(0, t - radius); j <= Math.min(env.length - 1, t + radius); j++) if (env[j] > v) { isMax = false; break; }
    if (!isMax || t / fps - last < minGap) continue;
    last = t / fps;
    out.push([+(t / fps).toFixed(3), Math.max(40, Math.min(127, Math.round(40 + 87 * v / top)))]);
  }
  return out;
}
