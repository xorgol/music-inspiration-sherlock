// Analysis pipeline, run in a module Web Worker. Mirrors sherlock/cli.py + viewer.build_data.
import * as F from "./features.js";
import * as X from "./match.js";
import { resample, percentile, median } from "./dsp.js";
import { fetchWithProgress, makeSession, separate } from "./separate.js";
import * as I from "./instruments.js";

const post = (type, payload, transfer = []) => self.postMessage({ type, ...payload }, transfer);

// 16-bit PCM stereo WAV, for listening to (and downloading) the separated stems
function wav16(chL, chR, sr) {
  const n = chL.length, buf = new ArrayBuffer(44 + n * 4), v = new DataView(buf);
  const str = (o, x) => { for (let i = 0; i < x.length; i++) v.setUint8(o + i, x.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + n * 4, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 4, true);
  v.setUint16(32, 4, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, n * 4, true);
  const q = x => Math.max(-32768, Math.min(32767, Math.round(x * 32767)));
  for (let i = 0, o = 44; i < n; i++, o += 4) { v.setInt16(o, q(chL[i]), true); v.setInt16(o + 2, q(chR[i]), true); }
  return buf;
}
const step = (id, frac, detail = "") => post("progress", { id, frac, detail });

let corpora = null, ortMod = null;
async function loadOrt(base) {
  if (ortMod) return ortMod;
  ortMod = await import(base + "ort.webgpu.min.mjs");
  ortMod.env.wasm.wasmPaths = base;
  ortMod.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, navigator.hardwareConcurrency || 2)) : 1;
  return ortMod;
}
const where = (providers, ort) => providers[0] === "webgpu" ? "GPU (WebGPU)"
  : `CPU (WebAssembly, ${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? "s" : ""})`;
async function loadCorpora(base) {
  if (corpora) return corpora;
  step("corpora", 0, "downloading");
  const [c, m, n] = await Promise.all(["chords.json", "melodies.json", "harmony_null.json"].map(f => fetch(base + f).then(r => {
    if (!r.ok) throw new Error(`Could not load ${f}`); return r.json(); })));
  step("corpora", 0.6, "indexing");
  corpora = { harmony: new X.HarmonyCorpus(c), melody: new X.MelodyCorpus(m), nullPairs: n };
  step("corpora", 1, `${corpora.harmony.N.toLocaleString()} chord charts, ${corpora.melody.N.toLocaleString()} melodies`);
  return corpora;
}

const pct = (x, dist) => Math.round(dist.filter(v => v < x).length / Math.max(1, dist.length) * 100);
const r2 = x => Math.round(x * 100) / 100, r3 = x => Math.round(x * 1000) / 1000;
const keyName = (t, m) => X.PITCHES[t] + (m === "maj" ? " major" : " minor");

async function run({ name, mono, L, R, options }) {
  const t0 = performance.now();
  const duration = mono.length / F.SR;
  const C = await loadCorpora(options.dataBase);

  // 1. vocal separation ----------------------------------------------------
  let voc = null, inst = null, providers = null, stems = null;
  if (options.separate && L) {
    step("model", 0, "downloading 67 MB (once; cached afterwards)");
    const bytes = await fetchWithProgress(options.modelUrl, (f, d) => step("model", f, d));
    step("model", 1, "loading runtime");
    const ort = await loadOrt(options.ortBase);
    const s = await makeSession(ort, bytes, options.ep); providers = s.providers;
    step("model", 1, "ready");
    step("separate", 0, `running on ${where(providers, ort)}`);
    let warned = false;
    const t1 = performance.now();
    const sepRes = await separate(ort, s.session, L, R, (f, d) => {
      step("separate", f, d);
      const total = (performance.now() - t1) / 1000 / Math.max(f, 1e-6);
      if (!warned && f > 0 && total > 120) { warned = true; post("slow", { estimate: total }); }
    }, () => skipRequested);
    if (!sepRes) step("separate", 1, "skipped: using the full mix");
    else {
      const { vocL, vocR } = sepRes, v44 = new Float32Array(vocL.length);
      const instL = new Float32Array(vocL.length), instR = new Float32Array(vocL.length);
      for (let i = 0; i < vocL.length; i++) { instL[i] = L[i] - vocL[i]; instR[i] = R[i] - vocR[i]; }
      stems = { vocals: wav16(vocL, vocR, 44100), instrumental: wav16(instL, instR, 44100) };
      for (let i = 0; i < v44.length; i++) v44[i] = 0.5 * (vocL[i] + vocR[i]);
      voc = resample(v44, 44100, F.SR).subarray(0, mono.length);
      inst = new Float32Array(mono.length);
      for (let i = 0; i < mono.length; i++) inst[i] = mono[i] - (voc[i] || 0);
      step("separate", 1, `done in ${Math.round((performance.now() - t1) / 1000)} s`);
    }
    await s.session.release?.();
  }

  // 1b. instrument separation (opt-in) + per-instrument transcription -------
  let parts = {}, nStems = 0;
  if (options.instruments && L) {
    skipRequested = false;
    step("instmodel", 0, "downloading 285 MB (once; cached afterwards)");
    let bytes = await fetchWithProgress(options.demucsUrl, (f, d) => step("instmodel", f, d));
    step("instmodel", 1, "loading runtime");
    const ort = await loadOrt(options.ortBase);
    const s = await makeSession(ort, bytes, options.ep); bytes = null;
    providers = providers || s.providers;
    step("instmodel", 1, "ready");
    step("instseparate", 0, `${options.nStems} stems, running on ${where(s.providers, ort)}`);
    let warned = false;
    const t1 = performance.now();
    const res = await I.separateInstruments(ort, s.session, L, R, options.nStems, (f, d) => {
      step("instseparate", f, d);
      const total = (performance.now() - t1) / 1000 / Math.max(f, 1e-6);
      if (!warned && f > 0 && total > 180) { warned = true; post("slow", { step: "instseparate", estimate: total }); }
    }, () => skipRequested);
    await s.session.release?.();
    if (!res) { step("instseparate", 1, "skipped"); step("insttranscribe", 1, "skipped"); }
    else {
      step("instseparate", 1, `done in ${Math.round((performance.now() - t1) / 1000)} s`);
      nStems = options.nStems;
      stems = { ...(stems || {}), ...res };
      // basic-pitch is small and runs fastest on WebAssembly
      const bpBytes = await fetchWithProgress(options.basicPitchUrl, () => {});
      const bp = await ort.InferenceSession.create(bpBytes, { executionProviders: ["wasm"] });
      const keys = Object.keys(res);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i], at = f => step("insttranscribe", (i + f) / keys.length, k);
        at(0);
        const y = I.wavToMono22k(res[k]);
        if (k === "drums") parts.drums = I.drumOnsets(y).map(([t, n, v]) => [r3(t), n, v]);
        else {
          const act = await I.basicPitchActivations(ort, bp, y, at);
          const notes = I.joinRepeats(I.decodeNotes(act, I.PITCH_RANGE[k]));
          parts[k] = k === "bass" ? I.lowestLine(notes) : notes;
        }
        await new Promise(r => setTimeout(r, 0));
      }
      await bp.release?.();
      step("insttranscribe", 1, keys.map(k => `${k} ${parts[k].length}`).join(" · "));
    }
  }

  // 2. features --------------------------------------------------------------
  step("features", 0, "spectrum");
  const sp = F.spectralPass(mono, f => step("features", 0.6 * f, "spectrum"));
  const { tempo, peaks: tpk } = F.tempoEstimate(sp.onset);
  step("features", 0.7, "beats");
  const beats = F.beatTrack(sp.onset, tempo);
  const beatTimes = beats.map(F.fTime);
  const cm = new Array(12).fill(0);
  for (let t = 0; t < sp.nFrames; t++) for (let p = 0; p < 12; p++) cm[p] += sp.chroma[t * 12 + p];
  const key = F.estimateKey(cm);
  step("features", 0.8, "chords");
  const chords = F.chordEvents(F.recogniseChords(sp, beats), beatTimes, duration);
  const rhythm = F.rhythm(sp, beats, chords, tempo, tpk);
  step("features", 1, `${Math.round(tempo)} BPM · ${keyName(key.tonic, key.mode)}`);

  // 3. melody ----------------------------------------------------------------
  step("melody", 0, voc ? "vocal stem" : "full mix (no separation)");
  const notes = F.vocalNotes(voc || mono, f => step("melody", f));
  const ph = F.phrases(notes);
  const itv = p => X.toIntervals(X.collapse(p.map(n => n.pitch)));
  const hooks = F.recurringPhrases(ph, itv);
  step("melody", 1, `${notes.length} notes, ${ph.length} phrases`);

  // 4. structure ---------------------------------------------------------------
  const rawBlocks = voc ? F.vocalBlocks(voc, inst, duration) : [{ start: 0, end: +duration.toFixed(1), kind: "full mix" }];
  const blocks = F.splitLong(rawBlocks, chords);

  // 5. harmony ------------------------------------------------------------------
  step("harmony", 0, "loops");
  const clean = X.cleanChords(chords);
  const [tonic, mode] = X.tonicFromChords(clean, key.tonic, key.mode);
  const rel = X.relativeMajor(tonic, mode);
  const toks = X.degreeTokens(clean.map(c => [c[0], c[1]]), rel);
  const rn = seq => seq.map(id => X.degToRoman(id, mode)).join(" – ");
  const names = seq => seq.map(id => X.tokName(id, rel)).join(" – ");
  const loops = X.findLoops(toks).slice(0, 8).map((l, k) => {
    step("harmony", 0.1 + 0.3 * k / 8, "loop frequency");
    const st = C.harmony.loopStats(l.loop);
    return { loop: l.loop, roman: rn(l.loop), chords: names(l.loop), count: l.count, corpus_share: st.share, corpus_songs: st.count, examples: st.examples };
  });
  step("harmony", 0.45, "searching chord progressions");
  const whole = C.harmony.match(toks, { top: 10 });
  const lens = blocks.map(b => Math.max(6, clean.filter(c => c[2] < b.end && c[3] > b.start).length));
  const lo = Math.min(...lens) * 0.75, hi = Math.max(...lens) * 1.5;
  let nullH = C.nullPairs.filter(([Ln]) => Ln >= lo && Ln <= hi).map(p => p[1]);
  if (nullH.length < 40) {
    const m = median(lens);
    nullH = C.nullPairs.slice().sort((a, b) => Math.abs(Math.log(a[0] / m)) - Math.abs(Math.log(b[0] / m))).slice(0, 60).map(p => p[1]);
  }
  step("harmony", 1, whole.length ? `closest: ${whole[0].title}` : "no matches");

  // 6. melody matching -------------------------------------------------------------
  step("melmatch", 0, "searching melodies");
  const ptoks = ph.map(p => [p, itv(p)]).filter(([, t]) => t.length >= 5);
  const nullQ = X.melodyNullQueries(ptoks.map(x => x[1]));
  const allRes = C.melody.matchMany([...ptoks.map(x => x[1]), ...nullQ], { top: 3 });
  const mel = ptoks.map(([p, t], i) => [p, t, allRes[i]]);
  const nullM = allRes.slice(ptoks.length).map(r => r.length ? r[0].bits : 0);
  step("melmatch", 1, `${ptoks.length} phrases`);

  // 7. findings (port of viewer.build_data) ---------------------------------------
  const findings = [];
  whole.slice(0, 6).forEach((m, k) => {
    const a = m.q_start, Ln = m.length, s = clean[a][2], e = clean[Math.min(a + Ln - 1, clean.length - 1)][3];
    findings.push({ id: `h${k}`, kind: "harmony", title: m.title, who: m.artist || "", source: `ChoCo / ${m.partition}`,
      bits: m.evidence_bits, pct: pct(m.evidence_bits, nullH), ranges: [[r2(s), r2(e)]],
      song_chords: names(m.shared).split(" – "), roman: rn(m.shared).split(" – "),
      note: `Shares a ${Ln}-chord passage (key-relative). Their key: ${m.key}.`,
      midi_chords: clean.slice(a, a + Ln).map(([rt, q, cs, ce]) => [rt, q, r2(ce - cs)]) });
  });
  const medChord = r2(median(clean.map(c => c[3] - c[2])));
  loops.filter(l => l.corpus_share < 0.005).slice(0, 4).forEach((l, k) => {
    const Lp = l.loop.length, rots = new Set();
    for (let i = 0; i < Lp; i++) rots.add(l.loop.slice(i).concat(l.loop.slice(0, i)).join(","));
    const ranges = [];
    for (let j = 0; j + Lp <= toks.length; j++) if (rots.has(toks.slice(j, j + Lp).join(","))) {
      const s = clean[j][2], e = clean[j + Lp - 1][3], last = ranges[ranges.length - 1];
      if (last && s <= last[1] + 0.5) last[1] = r2(e); else ranges.push([r2(s), r2(e)]);
    }
    findings.push({ id: `l${k}`, kind: "loop", title: l.roman, who: l.chords, source: "ChoCo idiom frequency",
      share: l.corpus_share, count: l.corpus_songs, ranges, examples: l.examples.slice(0, 6),
      note: `Cycled ${l.count} times; used by ${(l.corpus_share * 100).toFixed(2)}% of corpus songs.`,
      midi_chords: [...l.loop, ...l.loop].map(id => [(rel + X.tokDeg(id)) % 12, X.tokQ(id), medChord]) });
  });
  mel.filter(x => x[2].length).sort((a, b) => b[2][0].bits - a[2][0].bits).slice(0, 8).forEach(([phr, t, ms], k) => {
    const m = ms[0];
    const cidx = []; phr.forEach((n, i) => { if (i === 0 || phr[i - 1].pitch !== n.pitch) cidx.push(i); });
    const a = m.q_start, Ln = m.intervals.length;
    const songNotes = []; for (let i = a; i < Math.min(a + Ln + 1, cidx.length); i++) songNotes.push(phr[cidx[i]]);
    const corp = X.collapse(C.melody.pitches(m.idx)).slice(m.c_start, m.c_start + Ln + 1);
    const shift = corp.length ? songNotes[0].pitch - corp[0] : 0;
    findings.push({ id: `m${k}`, kind: "melody", title: m.title, who: m.composer || "", source: `music21 / ${m.collection}`,
      bits: m.bits, pct: pct(m.bits, nullM), ranges: [[r2(songNotes[0].start), r2(songNotes[songNotes.length - 1].end)]],
      song_pitches: songNotes.map(n => n.pitch),
      song_notes: phr.filter(n => n.start >= songNotes[0].start && n.start <= songNotes[songNotes.length - 1].start)
        .map(n => [r3(n.start - songNotes[0].start), r3(n.end - n.start), n.pitch]),
      ref_step: r3(median(songNotes.map(n => n.end - n.start))),
      ref_pitches: corp.map(p => p + shift), shift,
      note: `${Ln + 1} notes with identical intervals (reference transposed ${shift >= 0 ? "+" : ""}${shift} semitones).` });
  });
  hooks.slice(0, 5).forEach(h => findings.push({ id: `k${h.label}`, kind: "hook", title: `Recurring phrase ${h.label}`,
    who: `${h.spans.length} occurrences`, source: "self-similarity", ranges: h.spans, song_pitches: h.pitches, song_notes: h.notes,
    note: "The vocal line comes back to this phrase; often a chorus or refrain." }));

  const data = {
    meta: { title: name, duration: r2(duration), key: keyName(tonic, mode), tonic, mode, rel_major: rel,
      tempo: Math.round(tempo * 10) / 10, group: rhythm.meter_from_harmonic_rhythm,
      groove: rhythm.groove_templates[0]?.[1] || "", phase: rhythm.meter_phase || 0, n_songs: C.harmony.N, n_tunes: C.melody.N,
      null_h: [50, 95].map(q => Math.round(percentile(nullH, q) * 10) / 10),
      null_m: [50, 99].map(q => Math.round(percentile(nullM, q) * 10) / 10),
      separated: !!voc, stems: nStems, providers, seconds: Math.round((performance.now() - t0) / 1000) },
    peaks: F.peaks(mono),
    notes: notes.map(n => [r3(n.start), r3(n.end), n.pitch]),
    chords: clean.map(([rt, q, s, e]) => [r2(s), r2(e), X.PITCHES[rt] + (q === "m" ? "m" : "")]),
    beats: beatTimes.map(r3),
    parts,
    blocks, findings,
  };
  const summary = { key: data.meta.key, tempo, rhythm, loops: loops.map(({ loop, ...l }) => l), whole, hooks,
    raw_chords: chords.map(c => [r2(c.start), r2(c.end), c.label]), n_notes: notes.length };
  post("done", { data, summary, stems }, stems ? Object.values(stems) : []);
}

let skipRequested = false;
self.onmessage = async (e) => {
  if (e.data?.type === "skipSeparation") { skipRequested = true; return; }
  try { await run(e.data); }
  catch (err) { post("error", { message: String(err?.message || err), stack: String(err?.stack || "") }); }
};
