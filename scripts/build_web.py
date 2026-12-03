"""Export what the in-browser analyser needs into docs/:

  docs/data/chords.json     ChoCo songs with a key: title, artist, partition, key, and the
                            key-relative chord sequence encoded one character per chord
  docs/data/melodies.json   symbolic melodies: title, composer, collection, first pitch and the
                            interval sequence encoded one character per interval
  docs/data/harmony_null.json  (query length, best-match evidence) pairs for random corpus
                            excerpts, used to calibrate harmonic matches
  docs/app/viewer_template.html  copy of the viewer page template
  docs/models/UVR-MDX-NET-Voc_FT.onnx  vocal-separation model (served same-origin)
  docs/models/basic-pitch-nmp.onnx     basic-pitch model, from the installed basic-pitch package

Run after scripts/fetch_corpora.sh:  python3 scripts/build_web.py
"""
from __future__ import annotations

import json
import pickle
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sherlock.corpus import load                      # noqa: E402
from sherlock.harmony import HarmonyIndex, match_tokens, norm_title   # noqa: E402
from sherlock.melody_match import collapse, to_intervals  # noqa: E402
from sherlock.theory import DEG                       # noqa: E402

TOKENS = [d + q for d in DEG for q in "Mmd"]          # 36 chord tokens
TOK2CH = {t: chr(48 + i) for i, t in enumerate(TOKENS)}   # '0'..'S'


def enc_chords(toks):
    return "".join(TOK2CH[t] for t in toks)


def enc_intervals(iv):
    return "".join(chr(65 + i + 12) for i in iv)          # -12..12 -> 'A'..'Y'


def main(n_null=240):
    out = ROOT / "docs"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "app").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)

    hidx_path = ROOT / "out" / "harmony_index.pkl"
    hidx = pickle.loads(hidx_path.read_bytes()) if hidx_path.exists() else HarmonyIndex(load(ROOT / "out" / "choco_index.pkl"))
    songs = [[r["title"], r["artist"], r["partition"], r["key"], enc_chords(t)]
             for r, t in zip(hidx.rows, hidx.tokens)]
    (out / "data" / "chords.json").write_text(json.dumps({"tokens": TOKENS, "songs": songs},
                                                         separators=(",", ":"), ensure_ascii=False))
    print("chords:", len(songs))

    rows = pickle.loads((ROOT / "out" / "melody_corpus.pkl").read_bytes())
    mel = []
    for r in rows:
        p = collapse(r["pitches"])
        mel.append([r["title"], r["composer"], r["collection"], p[0], enc_intervals(to_intervals(p))])
    (out / "data" / "melodies.json").write_text(json.dumps(mel, separators=(",", ":"), ensure_ascii=False))
    print("melodies:", len(mel))

    # Null: random excerpts of many lengths used as queries (own title excluded)
    rng = random.Random(0)
    pool = [i for i, t in enumerate(hidx.tokens) if len(t) >= 12 and hidx.rows[i]["title"]]
    pairs = []
    for k in range(n_null):
        i = rng.choice(pool)
        L = min(rng.choice([8, 12, 16, 24, 32, 48, 64, 96, 128, 192]), len(hidx.tokens[i]))
        s = rng.randrange(0, len(hidx.tokens[i]) - L + 1)
        m = match_tokens(hidx, hidx.tokens[i][s:s + L], top=1, exclude_title=norm_title(hidx.rows[i]["title"]))
        pairs.append([L, m[0]["evidence_bits"] if m else 0.0])
        if k % 40 == 0:
            print("null", k, file=sys.stderr)
    (out / "data" / "harmony_null.json").write_text(json.dumps(pairs))

    shutil.copy(ROOT / "sherlock" / "viewer_template.html", out / "app" / "viewer_template.html")
    model = ROOT / "models" / "UVR-MDX-NET-Voc_FT.onnx"
    if model.exists():
        shutil.copy(model, out / "models" / model.name)
    try:
        import basic_pitch
        bp = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
        if bp.exists():
            (out / "models").mkdir(exist_ok=True)
            shutil.copy(bp, out / "models" / "basic-pitch-nmp.onnx")
    except ImportError:
        print("basic-pitch not installed: docs/models/basic-pitch-nmp.onnx not updated")


if __name__ == "__main__":
    main()
