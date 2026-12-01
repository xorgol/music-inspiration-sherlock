"""Symbolic melody reference corpus: music21's bundled corpus (folk: Essen, O'Neill's 1850,
Ryan's Mammoth Collection, Nottingham, Aird's Airs; Bach, Palestrina, classical…) plus
OpenEWLD lead sheets (public-domain popular songs/standards from Wikifonia).

Each tune is stored as its top-line pitch sequence with repeated notes collapsed.
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

COLLECTIONS = ["essenFolksong", "oneills1850", "ryansMammoth", "nottingham-dataset", "airdsAirs",
               "miscFolk", "bach", "beethoven", "mozart", "haydn", "schubert", "chopin",
               "handel", "verdi", "joplin", "leadSheet", "corelli", "monteverdi", "trecento",
               "schumann_robert", "schumann_clara", "weber", "beach", "liliuokalani"]


def _top_line(score):
    from music21 import note, chord
    parts = getattr(score, "parts", None)
    src = parts[0] if parts is not None and len(parts) else score
    seq = []
    for el in src.recurse().notes:
        if isinstance(el, chord.Chord):
            p = max(x.midi for x in el.pitches)
        elif isinstance(el, note.Note):
            p = el.pitch.midi
        else:
            continue
        if el.duration.isGrace:
            continue
        if seq and seq[-1] == p:
            continue
        seq.append(p)
    return seq


def _meta(s, fallback):
    md = getattr(s, "metadata", None)
    title = (md.title if md and md.title else "") or fallback
    comp = (md.composer if md and md.composer else "") or ""
    return title, comp


def _parse(path: str):
    from music21 import converter, stream
    out = []
    try:
        obj = converter.parse(path, forceSource=False)
    except Exception:
        return out
    scores = obj.scores if isinstance(obj, stream.Opus) else [obj]
    coll = path.split("/corpus/")[-1].split("/")[0] if "/corpus/" in path else "OpenEWLD"
    for k, s in enumerate(scores):
        try:
            seq = _top_line(s)
        except Exception:
            continue
        if len(seq) < 8:
            continue
        title, comp = _meta(s, Path(path).stem + (f"#{k}" if len(scores) > 1 else ""))
        out.append({"collection": coll, "title": str(title), "composer": str(comp),
                    "file": path, "pitches": seq})
    return out


def build(out: Path, ewld_dir=Path("corpora/OpenEWLD"), workers=2):
    from music21 import corpus
    paths = [str(p) for p in corpus.getCorePaths()
             if any(f"/corpus/{c}/" in str(p) for c in COLLECTIONS)]
    paths += [str(p) for p in Path(ewld_dir).rglob("*.mxl")]
    print(f"{len(paths)} files", file=sys.stderr)
    rows = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_parse, paths, chunksize=4)):
            rows.extend(r)
            if k % 200 == 0:
                print(k, len(rows), file=sys.stderr)
    print(f"{len(rows)} tunes", file=sys.stderr)
    out.write_bytes(pickle.dumps(rows))
    return rows


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "out/melody_index.pkl"))
