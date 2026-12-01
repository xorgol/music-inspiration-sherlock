"""Vocal separation with the open UVR MDX-Net 'Voc_FT' ONNX model (no PyTorch needed).

Model: https://github.com/TRvlvr/model_repo/releases (UVR-MDX-NET-Voc_FT.onnx)
Params from UVR's model_data: n_fft=7680, dim_f=3072, dim_t=2**8, compensate=1.021.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

MODEL_URL = ("https://github.com/TRvlvr/model_repo/releases/download/"
             "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx")
SR = 44100
N_FFT, HOP, DIM_F, DIM_T = 7680, 1024, 3072, 256
COMPENSATE = 1.021


def _stft(x):
    # x: (2, n) -> (4, DIM_F, DIM_T)  [L.re, L.im, R.re, R.im]
    S = np.stack([librosa.stft(c, n_fft=N_FFT, hop_length=HOP, window="hann", center=True,
                               pad_mode="reflect") for c in x])           # (2, F, T)
    S = S[:, :DIM_F]
    return np.stack([S[0].real, S[0].imag, S[1].real, S[1].imag]).astype(np.float32)


def _istft(X, length):
    F_full = N_FFT // 2 + 1
    out = []
    for c in range(2):
        Z = np.zeros((F_full, X.shape[-1]), dtype=np.complex64)
        Z[:DIM_F] = X[2 * c] + 1j * X[2 * c + 1]
        out.append(librosa.istft(Z, n_fft=N_FFT, hop_length=HOP, window="hann", center=True,
                                 length=length))
    return np.stack(out)


def separate_vocals(path, model_path, out_vocals=None, out_inst=None):
    import onnxruntime as ort
    mix, _ = librosa.load(str(path), sr=SR, mono=False)
    if mix.ndim == 1:
        mix = np.stack([mix, mix])
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    chunk = HOP * (DIM_T - 1)
    trim = N_FFT // 2
    gen = chunk - 2 * trim
    n = mix.shape[1]
    pad = gen - n % gen
    mp = np.concatenate([np.zeros((2, trim)), mix, np.zeros((2, pad)), np.zeros((2, trim))], axis=1)
    voc = []
    for i in range(0, n + pad, gen):
        w = mp[:, i:i + chunk]
        X = _stft(w)[None]
        Y = sess.run(None, {"input": X})[0][0]
        v = _istft(Y, chunk)
        voc.append(v[:, trim:-trim])
    voc = np.concatenate(voc, axis=1)[:, :n] * COMPENSATE
    inst = mix - voc
    if out_vocals:
        sf.write(out_vocals, voc.T, SR)
    if out_inst:
        sf.write(out_inst, inst.T, SR)
    return voc, inst
