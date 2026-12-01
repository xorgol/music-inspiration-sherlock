// Signal-processing primitives: mixed-radix FFT (radix 2/3/4/5, any n made of those),
// windowed STFT that packs two real frames per complex FFT, overlap-add iSTFT, resampling.

const plans = new Map();

function factorize(n) {
  const f = [];
  for (const p of [4, 2, 3, 5]) while (n % p === 0) { f.push(p); n /= p; }
  if (n !== 1) throw new Error("FFT size must factor into 2, 3, 5");
  return f;
}

function plan(n) {
  let P = plans.get(n);
  if (P) return P;
  const twr = new Float64Array(n), twi = new Float64Array(n);
  for (let k = 0; k < n; k++) { twr[k] = Math.cos(-2 * Math.PI * k / n); twi[k] = Math.sin(-2 * Math.PI * k / n); }
  P = { n, f: factorize(n), twr, twi, tr: new Float64Array(n), ti: new Float64Array(n), sr: new Float64Array(8), si: new Float64Array(8) };
  plans.set(n, P);
  return P;
}

// recursive decimation in time; out arrays receive the transform of in[inOff + k*stride]
function rec(P, inR, inI, inOff, stride, outR, outI, outOff, n, fi) {
  const p = P.f[fi], m = n / p;
  if (m === 1) {
    for (let k = 0; k < p; k++) { outR[outOff + k] = inR[inOff + k * stride]; outI[outOff + k] = inI[inOff + k * stride]; }
  } else {
    for (let k = 0; k < p; k++) rec(P, inR, inI, inOff + k * stride, stride * p, outR, outI, outOff + k * m, m, fi + 1);
  }
  const N = P.n, tstep = N / n, twr = P.twr, twi = P.twi, sr = P.sr, si = P.si;
  for (let j = 0; j < m; j++) {
    // twiddle inputs: x_k *= W_n^{j k}
    for (let k = 0; k < p; k++) {
      const idx = outOff + k * m + j, xr = outR[idx], xi = outI[idx];
      if (k === 0 || j === 0) { sr[k] = xr; si[k] = xi; continue; }
      const t = (j * k * tstep) % N, wr = twr[t], wi = twi[t];
      sr[k] = xr * wr - xi * wi; si[k] = xr * wi + xi * wr;
    }
    if (p === 2) {
      outR[outOff + j] = sr[0] + sr[1]; outI[outOff + j] = si[0] + si[1];
      outR[outOff + m + j] = sr[0] - sr[1]; outI[outOff + m + j] = si[0] - si[1];
    } else if (p === 4) {
      const ar = sr[0] + sr[2], ai = si[0] + si[2], br = sr[0] - sr[2], bi = si[0] - si[2];
      const cr = sr[1] + sr[3], ci = si[1] + si[3], dr = sr[1] - sr[3], di = si[1] - si[3];
      outR[outOff + j] = ar + cr; outI[outOff + j] = ai + ci;
      outR[outOff + 2 * m + j] = ar - cr; outI[outOff + 2 * m + j] = ai - ci;
      // -i * d
      outR[outOff + m + j] = br + di; outI[outOff + m + j] = bi - dr;
      outR[outOff + 3 * m + j] = br - di; outI[outOff + 3 * m + j] = bi + dr;
    } else {
      // generic small DFT (p = 3, 5)
      const ps = N / p;
      for (let q = 0; q < p; q++) {
        let accr = 0, acci = 0;
        for (let k = 0; k < p; k++) {
          const t = ((q * k) % p) * ps, wr = twr[t], wi = twi[t];
          accr += sr[k] * wr - si[k] * wi; acci += sr[k] * wi + si[k] * wr;
        }
        outR[outOff + q * m + j] = accr; outI[outOff + q * m + j] = acci;
      }
    }
  }
}

/** In-place complex FFT (inverse=true gives the unnormalised inverse). */
export function fft(re, im, inverse = false) {
  const n = re.length, P = plan(n);
  if (inverse) for (let k = 0; k < n; k++) im[k] = -im[k];
  P.tr.set(re); P.ti.set(im);
  rec(P, P.tr, P.ti, 0, 1, re, im, 0, n, 0);
  if (inverse) for (let k = 0; k < n; k++) im[k] = -im[k];
}

export function hann(n, periodic = true) {
  const w = new Float64Array(n), d = periodic ? n : n - 1;
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / d);
  return w;
}

/**
 * Magnitude STFT, streamed: calls onFrame(t, mag) for each frame (mag is reused, copy if kept).
 * center=true pads by nfft/2 (reflect), like librosa. Two real frames share one complex FFT.
 * winLen <= nfft allows zero-padding.
 */
export function stftMag(x, nfft, hop, onFrame, { winLen = nfft, center = true } = {}) {
  const w = hann(winLen), pad = center ? nfft >> 1 : 0, n = x.length;
  const nFrames = 1 + Math.floor((n + 2 * pad - nfft) / hop);
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  const half = nfft >> 1, magA = new Float32Array(half + 1), magB = new Float32Array(half + 1);
  const woff = (nfft - winLen) >> 1;
  const sample = (i) => {                    // reflect padding
    if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i;
    return (i >= 0 && i < n) ? x[i] : 0;
  };
  for (let t = 0; t < nFrames; t += 2) {
    re.fill(0); im.fill(0);
    const s0 = t * hop - pad, s1 = s0 + hop, two = t + 1 < nFrames;
    for (let k = 0; k < winLen; k++) {
      re[woff + k] = sample(s0 + woff + k) * w[k];
      if (two) im[woff + k] = sample(s1 + woff + k) * w[k];
    }
    fft(re, im);
    for (let k = 0; k <= half; k++) {
      const k2 = (nfft - k) % nfft;
      const ar = (re[k] + re[k2]) / 2, ai = (im[k] - im[k2]) / 2;      // frame A
      const br = (im[k] + im[k2]) / 2, bi = -(re[k] - re[k2]) / 2;     // frame B
      magA[k] = Math.hypot(ar, ai); magB[k] = Math.hypot(br, bi);
    }
    onFrame(t, magA);
    if (two) onFrame(t + 1, magB);
  }
  return nFrames;
}

/** Polyphase-free windowed-sinc resampler for integer-ish ratios (good enough for analysis). */
export function resample(x, srIn, srOut) {
  if (srIn === srOut) return Float32Array.from(x);
  const ratio = srOut / srIn, n = Math.floor(x.length * ratio), y = new Float32Array(n);
  const cutoff = Math.min(1, ratio) * 0.95, half = 16;
  for (let i = 0; i < n; i++) {
    const c = i / ratio, c0 = Math.floor(c);
    let acc = 0, ws = 0;
    for (let k = c0 - half + 1; k <= c0 + half; k++) {
      if (k < 0 || k >= x.length) continue;
      const d = c - k, a = Math.PI * d * cutoff;
      const s = d === 0 ? 1 : Math.sin(a) / a;
      const win = 0.5 + 0.5 * Math.cos(Math.PI * d / half);
      acc += x[k] * s * win; ws += s * win;
    }
    y[i] = ws ? acc / ws : 0;
  }
  return y;
}

export function median(arr) {
  const a = Float64Array.from(arr).sort();
  const n = a.length;
  return n ? (n % 2 ? a[(n - 1) >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2) : 0;
}

export function percentile(arr, q) {
  const a = Float64Array.from(arr).sort();
  if (!a.length) return 0;
  const pos = (a.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}

export function medianFilter(x, size) {
  const h = size >> 1, out = new Float64Array(x.length), buf = [];
  for (let i = 0; i < x.length; i++) {
    buf.length = 0;
    for (let k = i - h; k <= i + h; k++) buf.push(x[Math.min(x.length - 1, Math.max(0, k))]);
    buf.sort((a, b) => a - b);
    out[i] = buf[h];
  }
  return out;
}
