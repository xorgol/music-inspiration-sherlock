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
| Melodic matching | `sherlock/melody_match.py` | music21 corpus (folk: Essen, O'Neill, Ryan's Mammoth, Nottingham; Bach, classical) + OpenEWLD lead sheets |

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
