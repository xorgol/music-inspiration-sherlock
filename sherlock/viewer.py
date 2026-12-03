"""Interactive HTML viewer: waveform, transcribed vocal line on a grand staff with chord
symbols, and highlighted similarity findings (harmony, melody, recurring hooks).

The page is a single self-contained HTML file (data inlined as JSON). Audio is either
referenced by relative path (default, works when the page sits next to the project),
inlined as base64 (--embed-audio), or loaded by the viewer with a file picker.
"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import librosa

from .theory import key_name, relative_major, PITCHES
from . import harmony as H
from . import melody_match as MM

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def _peaks(path, n=2400):
    y, sr = librosa.load(str(path), sr=11025, mono=True)
    hop = int(np.ceil(len(y) / n))
    y = np.pad(y, (0, hop * n - len(y)))
    Y = y.reshape(n, hop)
    m = float(np.abs(y).max() + 1e-9)
    return [[round(float(a) / m, 3), round(float(b) / m, 3)] for a, b in zip(Y.min(1), Y.max(1))]


def _poly_notes(mid):
    """basic-pitch's polyphonic transcription of the full mix, for the multitrack MIDI export."""
    if not mid or not Path(mid).exists():
        return []
    import pretty_midi
    notes = [n for i in pretty_midi.PrettyMIDI(str(mid)).instruments if not i.is_drum for n in i.notes]
    return [[round(n.start, 3), round(n.end, 3), int(n.pitch), int(n.velocity)]
            for n in sorted(notes, key=lambda n: (n.start, n.pitch))]


def _pct(x, dist):
    return round(float((np.asarray(dist) < x).mean() * 100))


def _collapsed_with_index(notes):
    idx, out = [], []
    for k, n in enumerate(notes):
        if not out or out[-1] != n.pitch:
            out.append(n.pitch)
            idx.append(k)
    return out, idx


def build_data(audio, r):
    f = r["features"]
    rel, mode = r["rel"], r["mode"]
    clean = r["clean"]
    null_h, null_m = np.asarray(r["null_h"]), np.asarray(r["null_m"])
    findings = []

    # --- harmony: whole-song relatives -----------------------------------
    for k, m in enumerate(r["whole"][:6]):
        a, L = m["q_start"], m["length"]
        s, e = clean[a][2], clean[min(a + L - 1, len(clean) - 1)][3]
        findings.append({
            "id": f"h{k}", "kind": "harmony",
            "title": m["title"], "who": m["artist"] or "", "source": f"ChoCo / {m['partition']}",
            "bits": m["evidence_bits"], "pct": _pct(m["evidence_bits"], null_h),
            "ranges": [[round(s, 2), round(e, 2)]],
            "song_chords": r["names"](m["shared"]).split(" – "),
            "roman": r["rn"](m["shared"]).split(" – "),
            "note": f"Shares a {L}-chord passage (key-relative). Their key: {m['key']}.",
            "midi_chords": [[rt, q, round(ce - cs, 2)] for rt, q, cs, ce in clean[a:a + L]],
        })

    med_chord = round(float(np.median([e - s for _, _, s, e in clean])), 2)
    # --- harmony: distinctive loops (idioms) ------------------------------
    toks_all = [H.DEG[(rt - rel) % 12] + q for rt, q, *_ in clean]
    for k, l in enumerate([l for l in r["loops"] if l["corpus_share"] < 0.005][:4]):
        # find occurrences of the loop's tokens in the song
        names = l["chords"].split(" – ")
        loop_toks = [H.DEG[(PITCHES.index(n.rstrip("m")) - rel) % 12] + ("m" if n.endswith("m") else "M")
                     for n in names]
        Lp = len(loop_toks)
        rots = {tuple(loop_toks[i:] + loop_toks[:i]) for i in range(Lp)}
        ranges = []
        for j in range(len(toks_all) - Lp + 1):
            if tuple(toks_all[j:j + Lp]) in rots:
                s, e = clean[j][2], clean[j + Lp - 1][3]
                if ranges and s <= ranges[-1][1] + 0.5:
                    ranges[-1][1] = round(e, 2)
                else:
                    ranges.append([round(s, 2), round(e, 2)])
        findings.append({
            "id": f"l{k}", "kind": "loop",
            "title": l["roman"], "who": l["chords"], "source": "ChoCo idiom frequency",
            "share": l["corpus_share"], "count": l["corpus_songs"],
            "ranges": ranges, "examples": l["examples"][:6],
            "midi_chords": [[(rel + H.DEG.index(tk[:-1])) % 12, tk[-1], med_chord] for tk in loop_toks] * 2,
            "note": f"Cycled {l['count']} times; used by {l['corpus_share']*100:.2f}% of corpus songs.",
        })

    # --- melody ------------------------------------------------------------
    mel = sorted([x for x in r["mel"] if x[2]], key=lambda x: -x[2][0]["bits"])[:8]
    midx = r["midx"]
    for k, (phr, t, ms) in enumerate(mel):
        m = ms[0]
        coll, cidx = _collapsed_with_index(phr)
        a, L = m["q_start"], len(m["intervals"])
        song_notes = [phr[cidx[i]] for i in range(a, min(a + L + 1, len(cidx)))]
        corp = MM.collapse(midx.rows[m["idx"]]["pitches"])[m["c_start"]: m["c_start"] + L + 1]
        shift = song_notes[0].pitch - corp[0] if corp else 0
        findings.append({
            "id": f"m{k}", "kind": "melody",
            "title": m["title"], "who": m["composer"] or "", "source": f"music21 / {m['collection']}",
            "bits": m["bits"], "pct": _pct(m["bits"], null_m),
            "ranges": [[round(song_notes[0].start, 2), round(song_notes[-1].end, 2)]],
            "song_pitches": [n.pitch for n in song_notes],
            "song_notes": [[round(n.start - song_notes[0].start, 3), round(n.end - n.start, 3), n.pitch]
                           for n in phr if song_notes[0].start <= n.start <= song_notes[-1].start],
            "ref_step": round(float(np.median([n.end - n.start for n in song_notes])), 3),
            "ref_pitches": [p + shift for p in corp],
            "shift": shift,
            "note": f"{L + 1} notes with identical intervals (reference transposed {shift:+d} semitones).",
        })

    # --- recurring hooks ----------------------------------------------------
    for h in r["hooks"][:5]:
        findings.append({
            "id": f"k{h['label']}", "kind": "hook", "title": f"Recurring phrase {h['label']}",
            "who": f"{len(h['spans'])} occurrences", "source": "self-similarity",
            "ranges": h["spans"], "song_pitches": h["pitches"], "song_notes": h["notes"],
            "note": "The vocal line comes back to this phrase; often a chorus or refrain.",
        })

    ph = r["rhythm"]
    data = {
        "meta": {
            "title": Path(audio).stem, "duration": round(f.duration, 2),
            "key": key_name(r["tonic"], mode), "tonic": r["tonic"], "mode": mode,
            "rel_major": rel, "tempo": round(f.tempo, 1), "group": ph["meter_from_harmonic_rhythm"],
            "groove": ph["groove_templates"][0][1] if ph["groove_templates"] else "",
            "phase": int(ph.get("meter_phase", 0)),
            "stems": int(r.get("n_stems") or 0),
            "n_songs": r["n_songs"], "n_tunes": r["n_tunes"],
            "null_h": [round(float(np.percentile(null_h, q)), 1) for q in (50, 95)],
            "null_m": [round(float(np.percentile(null_m, q)), 1) for q in (50, 99)],
        },
        "peaks": _peaks(audio),
        "notes": [[round(n.start, 3), round(n.end, 3), int(n.pitch)] for n in r["notes"]],
        "chords": [[round(s, 2), round(e, 2), PITCHES[rt] + ("m" if q == "m" else "")] for rt, q, s, e in clean],
        "beats": [round(float(b), 3) for b in f.beat_times],
        "poly": _poly_notes(r.get("poly_mid")),
        "parts": r.get("parts") or {},
        "blocks": r["blocks"],
        "findings": findings,
    }
    return data


def _mp3_bytes(wav):
    """Encode a stem as VBR MP3 (a 44.1 kHz stereo WAV would be ~10 MB per minute)."""
    import soundfile as sf
    y, sr = sf.read(str(wav), dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="MP3", compression_level=0.3)
    return buf.getvalue()


def _mp3_data_url(wav):
    return "data:audio/mpeg;base64," + base64.b64encode(_mp3_bytes(wav)).decode()


STEM_ORDER = ("vocals", "instrumental", "drums", "bass", "guitar", "piano", "other")


def write_viewer(audio, result, out_path: Path, audio_src=None, embed_audio=False, stems=None, audio_dir=None):
    """stems: optional {name: wav path} (vocals, instrumental, drums, bass, guitar, piano, other); the
    viewer offers a Listen to / Download button for each. Audio is embedded (embed_audio: stems as MP3),
    written as MP3 files into audio_dir and linked, or else linked where it is."""
    data = build_data(audio, result)
    out_dir = Path(out_path).resolve().parent
    rel = lambda f: os.path.relpath(Path(f).resolve(), out_dir)
    stems = {k: Path(stems[k]) for k in STEM_ORDER if stems and stems.get(k) and Path(stems[k]).exists()}
    title = data["meta"]["title"]
    if embed_audio:
        b64 = base64.b64encode(Path(audio).read_bytes()).decode()
        src = f"data:audio/mpeg;base64,{b64}"
        stem_src = {k: _mp3_data_url(v) for k, v in stems.items()}
    elif audio_dir is not None:
        d = Path(audio_dir); d.mkdir(parents=True, exist_ok=True)
        mix = d / f"{title}.mix{Path(audio).suffix.lower()}"
        mix.write_bytes(Path(audio).read_bytes())
        src, stem_src = rel(mix), {}
        for k, v in stems.items():
            f = d / f"{title}.{k}.mp3"
            if not f.exists() or f.stat().st_mtime < v.stat().st_mtime:
                f.write_bytes(_mp3_bytes(v))
            stem_src[k] = rel(f)
    else:
        src = audio_src if audio_src is not None else rel(audio)
        stem_src = {k: rel(v) for k, v in stems.items()}
    stem_src = stem_src or None
    html = TEMPLATE.read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("__DATA__", payload).replace("__AUDIO_SRC__", json.dumps(src))
    html = html.replace("__STEMS__", json.dumps(stem_src))
    html = html.replace("__TITLE__", data["meta"]["title"].replace("<", ""))
    Path(out_path).write_text(html)
    return out_path
