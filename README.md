# Music Inspiration Sherlock

Given a recording, find which passages are plausibly inspired by earlier music, by
analysing **harmony**, **melody** and **rhythm** with open-source MIR tools and matching
them against open reference corpora.

## Pipeline

| Stage | Module | Tools |
|---|---|---|
| Beats, meter, groove profile, swing | `sherlock/audio_features.py` | librosa |
| Key, chord recognition (template + Viterbi), structure | `sherlock/audio_features.py`, `sherlock/theory.py` | librosa |
| Vocal separation | `sherlock/separate.py` | UVR MDX-Net Voc_FT (ONNX, onnxruntime) |
| Melody transcription | `sherlock/melody.py` | harmonic-summation salience on the vocal stem; basic-pitch (polyphonic MIDI) |
| Harmonic matching | `sherlock/harmony.py`, `sherlock/corpus.py` | ChoCo (~42k chord annotations: Billboard, Isophonics, iReal Pro, Real Book, Wikifonia, Nottingham, …) |
| Structure (vocal/instrumental blocks, recurring hooks) | `sherlock/structure.py` | stems + phrase clustering |
| Rhythm / groove templates | `sherlock/rhythm.py` | librosa tempogram, band onsets |
| Melodic matching | `sherlock/melody_match.py`, `sherlock/melody_corpus.py` | music21 corpus (folk: Essen, O'Neill, Ryan's Mammoth, Nottingham; Bach, classical) + OpenEWLD lead sheets |

### How "inspiration" is scored
Chord sequences are encoded relative to the **relative-major tonic** of each song (so
minor-key i–bVI–bVII and major-key vi–IV–V are the same thing). Evidence for a match is
the **surprisal (bits)** of the passage the two songs share, under a trigram model of the
whole corpus: sharing a stock loop is cheap, sharing an unusual passage is expensive.
Melodic matches work the same way on interval sequences.

These are *leads*, not verdicts: the corpora cover jazz standards, US pop/rock charts and
folk/classical repertoire, not the whole history of recorded music.

## Usage

```bash
pip install -r requirements.txt && pip install --no-deps basic-pitch
./scripts/fetch_corpora.sh             # corpora + separation model + chord index
python3 -m sherlock.cli data/song.mp3  # writes out/<song>.report.md
```

Outputs land in `out/`: `<song>.report.md` (human-readable), `<song>.analysis.json`,
`<song>.features.json` (beats, chords, structure), `<song>.transcription.mid` (basic-pitch).

## First result: *Valli d'ombra*
See [`out/valli-ombra.report.md`](out/valli-ombra.report.md).

## Interactive viewer
Each run also writes `out/<song>.viewer.html`, a single self-contained page with:
- an overview waveform with section strip and coloured highlight bands (click or drag to seek),
- the transcribed vocal line on a grand staff (proportional time, chord symbols above, key signature,
  duration bars), which scrolls with playback, can be dragged and zoomed,
- a findings list (harmonic relatives, melodic relatives, recurring phrases, less common loops) with
  strength against the null distribution; selecting one highlights it and opens a side-by-side
  comparison (song phrase vs reference tune on staves, or the shared chord passage).

Audio is referenced relatively (`../data/<song>.mp3`); if it can't load, the page offers a file picker.
Use `--embed-audio` to inline it. Space = play/pause, ←/→ = ±5 s.

## Web app (runs entirely in the browser)

`docs/` is a static web app, served by GitHub Pages at
https://xorgol.github.io/music-inspiration-sherlock/. Drop in an audio file and the whole
analysis runs locally; the audio never leaves the user's machine.

| Step | Browser implementation (`docs/app/js/`) |
|---|---|
| Decoding / resampling | Web Audio `OfflineAudioContext` (`index.html`) |
| Vocal separation | same MDX-Net model via onnxruntime-web, WebGPU or multithreaded WebAssembly (`separate.js`) |
| STFT / FFT | mixed-radix FFT (radix 2/3/4/5), two real frames per complex FFT (`dsp.js`) |
| Beats, tempo, chroma, chords, key, rhythm, melody, structure | ports of the Python modules (`features.js`) |
| Harmonic / melodic matching, loops, null calibration | corpus scan with integer n-gram keys, same scoring (`match.js`) |
| Orchestration | module Web Worker (`worker.js`); results open in the same viewer template |

Data it loads (built by `python3 scripts/build_web.py` from the Python indexes):
`docs/data/chords.json` (42k key-relative chord sequences), `docs/data/melodies.json`
(14k interval sequences), `docs/data/harmony_null.json`, and the 67 MB separation model in
`docs/models/` (cached by the browser after the first run). `coi-serviceworker.js` makes the page
cross-origin isolated so WebAssembly can use several threads on GitHub Pages.

Checked against the Python pipeline on *Valli d'ombra*: same tempo and key, 86% beat-level chord
agreement, and 95% identical pitches where both vocal transcriptions are voiced.
Useful URL switches for testing: `?ep=wasm` (force CPU), `?ort=<base URL of onnxruntime-web dist>`.

The example analysis (`docs/demo/valli-ombra.html`) is the Python viewer generated with
`--embed-audio`.
