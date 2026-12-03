# Music Inspiration Sherlock

Given a recording, find which passages are plausibly inspired by earlier music, by
analysing **harmony**, **melody** and **rhythm** with open-source MIR tools and matching
them against open reference corpora.

The same analysis comes in two forms:

| | **Python version** (`sherlock/`) | **Web version** (`docs/`) |
|---|---|---|
| Where it runs | your machine, from the command line | any modern browser, at https://xorgol.github.io/music-inspiration-sherlock/ |
| Setup | Python packages, corpus downloads and index build, a model download | none: open the page and drop in a file |
| Privacy | local | local too: the audio never leaves the browser |
| Output | Markdown report, JSON, MIDI, vocal, instrumental and per-instrument stems (WAV), viewer page | the same viewer page (downloadable), the same stems (WAV) |
| Instrument separation | always (6 stems by default; `--stems 4` or `0`) | opt-in checkbox, 4 or 6 stems |
| Transcription | vocal-stem salience; basic-pitch on each instrument stem and on the full mix | vocal-stem salience; basic-pitch on each instrument stem |
| Role | reference implementation; builds the corpus indexes the web version uses | port of the Python pipeline for people who just want an answer |

Pick the **web version** to analyse a song quickly. Pick the **Python version** to change the
analysis, rebuild the corpora, get the written report, or batch-process files.

## How it works (both versions)

1. **Audio features**: beats, tempo, meter, swing and groove profile; chroma, chord recognition
   (templates + Viterbi smoothing) and key; section structure.
2. **Vocal separation** with the UVR MDX-Net *Voc_FT* model, so the sung melody can be
   transcribed from the vocal stem and the instruments analysed without it.
3. **Instrument separation** with Demucs v4 *htdemucs_6s*, into drums, bass, guitar, piano and
   other. In 4-stem mode guitar and piano are folded into *other*. The vocals still come from
   Voc_FT, which separates voices better; Demucs's vocal stem is discarded.
4. **Transcription**: harmonic-summation pitch salience on the vocal stem, turned into notes.
   Each pitched instrument stem goes through basic-pitch (Spotify), limited to the instrument's
   range. basic-pitch tends to chop a held note into touching repeats of the same pitch, so those
   are joined back into one note (a note played again after a real gap stays separate). The bass
   is then reduced to a single line. Drums become kick, snare and closed hi-hat
   hits from onset peaks in three frequency bands of the drum stem.
5. **Matching** against reference corpora:
   - *harmony*: ChoCo, ~42k chord annotations (Billboard, Isophonics, iReal Pro, Real Book,
     Wikifonia, Nottingham, …);
   - *melody*: ~14k tunes from the music21 corpus (folk: Essen, O'Neill, Ryan's Mammoth,
     Nottingham; Bach and other classical music) plus OpenEWLD lead sheets.
6. **Structure and self-similarity**: vocal and instrumental blocks, recurring hooks, less common loops.

### How "inspiration" is scored
Chord sequences are encoded relative to the **relative-major tonic** of each song (so
minor-key i–bVI–bVII and major-key vi–IV–V are the same thing). Evidence for a match is
the **surprisal (bits)** of the passage the two songs share, under a trigram model of the
whole corpus: sharing a stock loop is cheap, sharing an unusual passage is expensive.
Melodic matches work the same way on interval sequences. Each match is then compared with
the scores of random corpus excerpts (the *null distribution*). Anything below the 95th
percentile is treated as shared vocabulary, not as a lead.

These are *leads*, not verdicts. The corpora cover jazz standards, US pop/rock charts and
folk/classical repertoire, not the whole history of recorded music. Italian popular music
and most post-1990 rock and metal melodies are missing, so "no match" means "no match in
these corpora".

## The viewer (both versions)

Both versions show their results in the same single-page viewer (`sherlock/viewer_template.html`):
- an overview waveform with a section strip and coloured highlight bands (click or drag to seek);
- the transcribed vocal line on a grand staff, with proportional time, chord symbols and key signature.
  It scrolls with playback and can be dragged and zoomed;
- **Listen to: Mix / Vocals / Instrumental / Drums / Bass / Guitar / Piano / Other / Transcription only**:
  switches playback between the original recording, each separated stem (only those that were made)
  and the transcription alone. *Transcription only* mutes the recording but keeps it running as the clock, so the synth
  follows the timeline, seeking and zoom. Position and play/pause are kept when switching;
- **Download**: saves any stem as a file (WAV from the web app, MP3 from a Python page);
- *Transcription*: plays the transcribed melody, melody + chords, or (when the instruments were
  separated) all parts, drums included, on a simple synth alongside the audio;
- **⤓ MIDI tracks**: saves the transcription as a multitrack MIDI file for a DAW (see below);
- a findings list (harmonic relatives, melodic relatives, recurring phrases, less common loops) with
  each one's strength against the null distribution. Selecting one highlights it and opens a
  side-by-side comparison: the song phrase against the reference tune on staves, or the shared chord
  passage. Both can be played as MIDI or exported as `.mid`.

Keys: Space = play/pause, ←/→ = ±5 s.

### Multitrack MIDI export

**⤓ MIDI tracks** writes `<song>.transcription.mid`, a type-1 MIDI file with one track per part. Each
track has its own name, channel and General MIDI program, so in Logic, Ableton and other DAWs every part
imports onto its own track and you can give it any instrument:

| Track | Channel | GM program | Source |
|---|---|---|---|
| Vocal melody (transcribed) | 1 | 54 Voice Oohs | pitch tracking of the vocal stem |
| Bass (transcribed) | 3 | 34 Finger Bass | basic-pitch on the bass stem, reduced to one line |
| Guitar (transcribed) | 5 | 26 Steel Guitar | basic-pitch on the guitar stem (6 stems only) |
| Piano (transcribed) | 6 | 1 Piano | basic-pitch on the piano stem (6 stems only) |
| Other (transcribed) | 7 | 89 New Age Pad | basic-pitch on the *other* stem (with 4 stems: guitar, piano and the rest) |
| Drums (GM) | 10 | GM drum map | kick 36, snare 38, closed hi-hat 42 |
| Chords | 2 | 49 Strings | recognised chords, as triads |

Without instrument separation the bass track is **Bass (chord roots)**, a guide part built from the
chord roots, and the Python version adds **Full mix, polyphonic (basic-pitch)** on channel 4.

A conductor track holds a **tempo map that follows the detected beats**. Notes therefore sit on the
DAW's beat grid while keeping the recording's timing, and bar 1 is placed so the first detected downbeat
falls on a bar line. The time signature comes from the detected grouping (e.g. 3/4). The map follows
every beat, so the tempo wobbles a little from beat to beat, as the performance does. To line the MIDI up
with the recording in a DAW, open the `.mid` as a new project (or accept the file's tempo when importing),
then place the audio at bar 1 without letting the DAW time-stretch it to the project tempo.

How good the parts are depends on the separation. Drums and bass come out clean and their MIDI is
usable as it is. Guitar is good where it plays alone. The piano stem picks up other keyboards and
some guitar, so treat its MIDI as a sketch. *Other* (pads, strings, synths, backing vocals) is the
roughest. Choose 4 stems if the song has no clear guitar or piano: you get fewer, cleaner parts.

---

## Python version

### Install and run

```bash
pip install -r requirements.txt
```

```bash
pip install --no-deps basic-pitch
```

(basic-pitch's numpy pin breaks on Python 3.12+, so it is installed without its dependencies.)

```bash
./scripts/fetch_corpora.sh
```

This clones ChoCo and OpenEWLD into `corpora/` and downloads the two separation models into `models/`:
Voc_FT (67 MB) and Demucs htdemucs_6s (285 MB, pinned and checksummed). `--no-instruments` skips Demucs.
It then builds the chord index (`out/choco_index.pkl`) and the melody index (`out/melody_corpus.pkl`).

```bash
python3 -m sherlock.cli data/song.mp3
```

Options:
- `--stems 6|4|0`: instrument separation (default 6; 4 folds guitar and piano into *other*; 0 skips it).
  On a laptop CPU it adds about 2 minutes for a 6-minute song.
- `--out DIR`: where the outputs and caches go (default `out/`).
- `--viewer FILE`: where to write the viewer page (default `<out>/<song>.viewer.html`).
- `--audio-dir DIR`: write the mix and every stem as MP3 files into `DIR` and link them from the
  viewer, so the page and that folder can be published together (this is how the demo is built).
- `--embed-audio`: put the mix and the stems (as MP3) inside the viewer page, so the page works on
  its own. With seven stems this is about 10 MB per minute of audio.

Otherwise the viewer links to the audio and stems where they are, by relative path. If the mix can't
be found, it offers a file picker.
Intermediate results are cached in `out/`. Delete a song's files there to recompute them.

### Outputs (in `out/`)

| File | Contents |
|---|---|
| `<song>.report.md` | human-readable report: key, tempo, structure, harmonic and melodic relatives, loops, caveats |
| `<song>.viewer.html` | interactive viewer (see *The viewer* above) |
| `<song>.analysis.json` | all findings with scores and null-distribution percentiles |
| `<song>.features.json` | beats, chords, key, structure |
| `<song>.rhythm.json` | groove and rhythm analysis |
| `<song>.transcription.mid` | polyphonic transcription from basic-pitch |
| `<song>.vocals.wav`, `<song>.instrumental.wav` | separated stems (44.1 kHz stereo; instrumental = mix − vocals) |
| `<song>.{drums,bass,guitar,piano,other}.wav` | instrument stems (with `--stems 4`: drums, bass, `other4`) |
| `<song>.parts6.json` / `parts4.json` | per-instrument transcription: `[start, end, pitch, velocity]` notes, drums as `[time, GM note, velocity]` |

First result: [*Valli d'ombra*](out/valli-ombra.report.md).

### Modules

| Stage | Module | Tools |
|---|---|---|
| Beats, meter, groove profile, swing | `sherlock/audio_features.py` | librosa |
| Key, chord recognition, structure | `sherlock/audio_features.py`, `sherlock/theory.py` | librosa |
| Vocal separation | `sherlock/separate.py` | MDX-Net Voc_FT (ONNX, onnxruntime) |
| Instrument separation | `sherlock/separate.py` | Demucs htdemucs_6s (ONNX, onnxruntime) |
| Instrument transcription | `sherlock/instruments.py` | basic-pitch per stem; drum onsets |
| Melody transcription | `sherlock/melody.py` | salience on the vocal stem; basic-pitch |
| Harmonic matching | `sherlock/harmony.py`, `sherlock/corpus.py` | ChoCo |
| Structure (blocks, recurring hooks) | `sherlock/structure.py` | stems + phrase clustering |
| Rhythm / groove templates | `sherlock/rhythm.py` | librosa tempogram, band onsets |
| Melodic matching | `sherlock/melody_match.py`, `sherlock/melody_corpus.py` | music21 corpus + OpenEWLD |
| Report and orchestration | `sherlock/cli.py` | |
| Viewer page | `sherlock/viewer.py`, `sherlock/viewer_template.html` | |

---

## Web version

Open https://xorgol.github.io/music-inspiration-sherlock/ and drop in an MP3, WAV, FLAC, OGG or
M4A file (up to 15 minutes). Every step runs in the browser, in a Web Worker. When it finishes,
the results open in the same viewer the Python version writes. **Download this page** saves them
as one HTML file with the original audio embedded. The separated stems can be played and
downloaded (as WAV) from the viewer, but they aren't embedded in the downloaded page, which would
make it about 14 MB bigger per stem per minute of audio. Save them separately if you want to keep them. There is also an [example analysis](https://xorgol.github.io/music-inspiration-sherlock/demo/valli-ombra.html).

**Speed.** Vocal separation is the slow step, and it's optional (*Separate the vocals first*
checkbox). With a GPU (WebGPU in Chrome or Edge), a 4-minute song takes a minute or two.
On CPU only it takes 5–15 minutes, and the app offers to skip separation partway through.
Without separation the melody is taken from the full mix and is much less reliable.
The 67 MB model is downloaded on the first run and then cached by the browser.

**Instruments.** *Also separate the instruments* (off by default) adds the Demucs separation and the
per-instrument transcription, with a choice of 6 or 4 stems. The first time, it downloads a 285 MB
model from Hugging Face, cached afterwards. Measured on *Valli d'ombra* (6 min 18 s): about 100 s on
WebGPU (Chrome, Apple M-series) plus about 40 s of transcription; on CPU (WebAssembly) about 4 minutes,
with the same offer to skip. A 40-second excerpt takes under a minute either way. The note counts
match the Python version's to within about 1%.

### How it is built

| Step | Browser implementation (`docs/app/js/`) |
|---|---|
| Decoding / resampling | Web Audio `OfflineAudioContext`, with fallbacks to a realtime `AudioContext` and JS resampling (`index.html`) |
| Vocal separation | same MDX-Net model via onnxruntime-web 1.31.1 (jsDelivr), WebGPU or multithreaded WebAssembly (`separate.js`) |
| Instrument separation | same Demucs model, chunked with overlap-add, streamed into 16-bit WAVs to save memory (`instruments.js`) |
| Instrument transcription | basic-pitch ONNX on WebAssembly + a port of its note decoding; drum onsets (`instruments.js`) |
| STFT / FFT | mixed-radix FFT (radix 2/3/4/5), two real frames per complex FFT (`dsp.js`) |
| Beats, tempo, chroma, chords, key, rhythm, melody, structure | ports of the Python modules (`features.js`) |
| Harmonic / melodic matching, loops, null calibration | corpus scan with integer n-gram keys, same scoring (`match.js`) |
| Orchestration | module Web Worker (`worker.js`); results go into `app/viewer_template.html` |

`coi-serviceworker.js` makes the page cross-origin isolated, so WebAssembly can use several
threads on GitHub Pages.

**Agreement with Python.** On *Valli d'ombra* the two versions find the same tempo and key.
86% of beats get the same chord, and 95% of notes have the same pitch wherever both vocal
transcriptions have a sung note.

### Data files

The web version doesn't parse the corpora itself. It loads compact exports of the Python indexes:

| File | Contents |
|---|---|
| `docs/data/chords.json` | ~42k ChoCo songs with a key: metadata + key-relative chord sequence, one character per chord |
| `docs/data/melodies.json` | ~14k tunes: metadata, first pitch, interval sequence, one character per interval |
| `docs/data/harmony_null.json` | (query length, best-match evidence) pairs from random excerpts, for calibration |
| `docs/models/UVR-MDX-NET-Voc_FT.onnx` | vocal separation model, served from the same origin |
| `docs/models/basic-pitch-nmp.onnx` | basic-pitch model (230 KB), copied from the `basic-pitch` package |
| (Hugging Face) `kramp/htdemucs-6s-webgpu-onnx` | Demucs model, 285 MB: too big for GitHub, so fetched from Hugging Face at a pinned revision |
| `docs/app/viewer_template.html` | copy of `sherlock/viewer_template.html` |

Rebuild them after changing the corpora, the indexes or the viewer template. This needs the Python setup and `fetch_corpora.sh`:

```bash
python3 scripts/build_web.py
```

### Running it locally

Any static server works, for example:

```bash
python3 -m http.server -d docs 8000
```

Then open http://localhost:8000/. (`http.server` doesn't support HTTP range requests, so you can't
seek in audio *linked* from a page, as in the Python viewer. The web app plays from in-memory blobs,
so it's unaffected.) These URL switches help with testing:
- `?ep=wasm` forces CPU (WebAssembly) separation.
- `?decode=ctx` skips the `OfflineAudioContext` decoder and uses the realtime one. `?decode=js` tests the JS resampling fallback.
- `?ort=<URL>` loads onnxruntime-web from another base URL (a `dist/` folder).
- `?demucs=<URL>` loads the Demucs model from another URL (for example a local copy in `models/`).

### Publishing

GitHub Pages serves `docs/` from `main`, so a push to `main` updates the site.
`scripts/publish_github.sh` creates the repository and turns on Pages the first time.
It needs `gh` and a `gh auth login`.

---

## Keeping the two versions in sync

The Python code is the reference. The web version mirrors it:
- A change to feature extraction, chord recognition, melody transcription or scoring in
  `sherlock/` has to be ported by hand to `docs/app/js/features.js` or `match.js`; a change to
  instrument separation or transcription (`separate.py`, `instruments.py`) to `instruments.js`.
- A change to the corpora, the indexes or `sherlock/viewer_template.html` reaches the web version
  only after you rerun `python3 scripts/build_web.py`.
- After either kind of change, analyse the same file with both versions and compare tempo, key,
  chords and findings.

## Repository layout

```
sherlock/            Python pipeline, report and viewer generator
scripts/             fetch_corpora.sh, build_web.py, publish_github.sh
docs/                web version (GitHub Pages root)
  index.html         upload page, decoding, progress UI
  app/js/            worker, DSP, features, matching, separation, instruments
  app/               viewer template
  data/, models/     exported corpora, vocal separation and basic-pitch models
  demo/              example analysis (Python viewer, --audio-dir) and its MP3s
out/                 Python outputs for analysed songs
data/                input audio (not committed)
corpora/, models/    downloaded by fetch_corpora.sh (not committed)
```

## Credits and licences

- Vocal separation: UVR MDX-Net *Voc_FT* ([TRvlvr/model_repo](https://github.com/TRvlvr/model_repo)).
- Instrument separation: Demucs v4 *htdemucs_6s* by Meta AI (MIT), ONNX export by
  [kramp/htdemucs-6s-webgpu-onnx](https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx) (MIT).
- Polyphonic transcription: [basic-pitch](https://github.com/spotify/basic-pitch) by Spotify (Apache-2.0).
  `instruments.js` ports its windowing and note decoding.
- Corpora: [ChoCo](https://github.com/smashub/choco), the music21 corpus, [OpenEWLD](https://github.com/00sapo/OpenEWLD).
