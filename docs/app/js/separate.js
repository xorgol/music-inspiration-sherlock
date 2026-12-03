// Vocal separation in the browser: UVR MDX-Net "Voc_FT" (ONNX) with onnxruntime-web.
// Mirrors sherlock/separate.py: n_fft 7680, hop 1024, dim_f 3072, dim_t 256, compensate 1.021.
import { fft, hann } from "./dsp.js";

const N_FFT = 7680, HOP = 1024, DIM_F = 3072, DIM_T = 256, COMP = 1.021;
const CHUNK = HOP * (DIM_T - 1), TRIM = N_FFT / 2, GEN = CHUNK - 2 * TRIM;

export async function fetchWithProgress(url, onProgress, cacheName = "sherlock-models-v1") {
  let cache = null;
  try { cache = await caches.open(cacheName); const hit = await cache.match(url); if (hit) { onProgress?.(1, "cached"); return await hit.arrayBuffer(); } } catch (e) { cache = null; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status})`);
  // one copy in memory: fill a preallocated buffer while a tee of the stream goes into the cache
  const total = +res.headers.get("Content-Length") || 0;
  let body = res.body, stored = null;
  if (cache && total) {
    const [a, b] = body.tee(); body = a;
    stored = cache.put(url, new Response(b, { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(total) } })).catch(() => {});
  }
  const reader = body.getReader();
  let buf = new Uint8Array(total || 1 << 20), got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > buf.length) { const b2 = new Uint8Array(Math.max(buf.length * 2, got + value.length)); b2.set(buf.subarray(0, got)); buf = b2; }
    buf.set(value, got); got += value.length;
    onProgress?.(total ? got / total : 0, `${(got / 1e6).toFixed(0)}${total ? ` of ${(total / 1e6).toFixed(0)}` : ""} MB`);
  }
  if (stored) await stored;
  else if (cache) try { await cache.put(url, new Response(buf.slice(0, got), { headers: { "Content-Type": "application/octet-stream" } })); } catch (e) {}
  return got === buf.length ? buf.buffer : buf.slice(0, got).buffer;
}

export async function makeSession(ort, modelBytes, prefer = "auto") {
  let providers = ["wasm"];
  if (prefer !== "wasm") try {
    const ad = self.navigator?.gpu && await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    // skip software adapters (SwiftShader etc.): far slower than WebAssembly
    const fallback = ad && (ad.isFallbackAdapter || ad.info?.isFallbackAdapter || /swiftshader|software|llvmpipe/i.test(ad.info?.description || ad.info?.vendor || ""));
    if (ad && !fallback) providers = ["webgpu", "wasm"];
  } catch (e) {}
  const session = await ort.InferenceSession.create(modelBytes, { executionProviders: providers, graphOptimizationLevel: "all" });
  return { session, providers };
}

/** L, R: Float32Array at 44.1 kHz. Returns {vocL, vocR} (same length). */
export async function separate(ort, session, L, R, onProgress, shouldStop = () => false) {
  const n = L.length, pad = GEN - (n % GEN), total = TRIM + n + pad + TRIM;
  const mL = new Float32Array(total), mR = new Float32Array(total);
  mL.set(L, TRIM); mR.set(R, TRIM);
  const vocL = new Float32Array(n + pad), vocR = new Float32Array(n + pad);
  const win = hann(N_FFT), re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
  const input = new Float32Array(4 * DIM_F * DIM_T);
  const inName = session.inputNames[0], outName = session.outputNames[0];
  const nChunks = Math.ceil((n + pad) / GEN);
  // window-square normalisation for the iSTFT (identical for every chunk)
  const wss = new Float64Array(CHUNK + N_FFT);
  for (let t = 0; t < DIM_T; t++) for (let k = 0; k < N_FFT; k++) wss[t * HOP + k] += win[k] * win[k];
  const outL = new Float64Array(CHUNK + N_FFT), outR = new Float64Array(CHUNK + N_FFT);
  const half = N_FFT / 2;
  const t0 = performance.now();

  for (let c = 0; c < nChunks; c++) {
    await new Promise(r => setTimeout(r, 0));       // let messages (e.g. "skip") through
    if (shouldStop()) return null;
    const off = c * GEN;
    const sample = (arr, i) => {          // reflect padding of the chunk (torch/librosa center=True)
      if (i < 0) i = -i; if (i >= CHUNK) i = 2 * CHUNK - 2 - i;
      return arr[off + i] || 0;
    };
    // forward STFT, L and R packed in one complex FFT
    for (let t = 0; t < DIM_T; t++) {
      const s0 = t * HOP - half;
      for (let k = 0; k < N_FFT; k++) { re[k] = sample(mL, s0 + k) * win[k]; im[k] = sample(mR, s0 + k) * win[k]; }
      fft(re, im);
      for (let f = 0; f < DIM_F; f++) {
        const f2 = (N_FFT - f) % N_FFT;
        const lr = (re[f] + re[f2]) / 2, li = (im[f] - im[f2]) / 2;
        const rr = (im[f] + im[f2]) / 2, ri = -(re[f] - re[f2]) / 2;
        const base = f * DIM_T + t;
        input[base] = lr; input[DIM_F * DIM_T + base] = li;
        input[2 * DIM_F * DIM_T + base] = rr; input[3 * DIM_F * DIM_T + base] = ri;
      }
    }
    const feeds = { [inName]: new ort.Tensor("float32", input, [1, 4, DIM_F, DIM_T]) };
    const res = await session.run(feeds);
    const Y = res[outName].data;
    // inverse STFT: Z = Y_L + i Y_R (both hermitian) -> ifft gives L in real part, R in imag part
    outL.fill(0); outR.fill(0);
    const P = DIM_F * DIM_T;
    for (let t = 0; t < DIM_T; t++) {
      re.fill(0); im.fill(0);
      for (let f = 0; f < DIM_F; f++) {
        const b = f * DIM_T + t;
        const lr = Y[b], rr = Y[2 * P + b];
        const li = f ? Y[P + b] : 0, ri = f ? Y[3 * P + b] : 0;     // irfft ignores the DC imaginary part
        // Z[f] = Yl[f] + i Yr[f]
        re[f] += lr - ri; im[f] += li + rr;
        if (f > 0) {   // Z[N-f] = conj(Yl[f]) + i conj(Yr[f])
          const g = N_FFT - f;
          re[g] += lr + ri; im[g] += -li + rr;
        }
      }
      fft(re, im, true);
      const s0 = t * HOP;
      for (let k = 0; k < N_FFT; k++) { outL[s0 + k] += re[k] / N_FFT * win[k]; outR[s0 + k] += im[k] / N_FFT * win[k]; }
    }
    // undo centre padding, normalise, keep the trimmed middle of the chunk
    for (let i = 0; i < GEN; i++) {
      const j = i + TRIM + half, w = wss[j] > 1e-8 ? wss[j] : 1;
      const dst = off + i;
      if (dst < vocL.length) { vocL[dst] = outL[j] / w * COMP; vocR[dst] = outR[j] / w * COMP; }
    }
    const el = (performance.now() - t0) / 1000, eta = el / (c + 1) * (nChunks - c - 1);
    onProgress?.((c + 1) / nChunks, `chunk ${c + 1}/${nChunks}, ~${Math.ceil(eta)} s left`);
  }
  return { vocL: vocL.subarray(0, n), vocR: vocR.subarray(0, n) };
}
