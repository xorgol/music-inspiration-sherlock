"""Build a compact harmonic reference index from the ChoCo chord corpus
(https://github.com/smashub/choco, ~20k unique songs across Billboard, Isophonics,
iReal Pro, Real Book, Wikifonia, Nottingham, RWC-Pop, Weimar, When-in-Rome…).

Each entry: partition, title, artist, deduplicated chord sequence (root, M/m/d).
"""
from __future__ import annotations

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

from .theory import parse_harte, dedupe

CHOCO = Path("corpora/choco/partitions")


def _load_one(path: Path):
    try:
        d = json.loads(path.read_text())
    except Exception:
        return None
    seq = None
    key = None
    for ann in d.get("annotations", []):
        ns = ann.get("namespace", "")
        if ns.startswith("chord") and (seq is None or ns == "chord_harte"):
            raw = [parse_harte(str(o["value"])) for o in ann["data"]]
            seq = dedupe([c for c in raw if c is not None])
        elif ns.startswith("key") and key is None and ann["data"]:
            key = str(ann["data"][0]["value"])
    if not seq or len(seq) < 4:
        return None
    meta = d.get("file_metadata", {})
    sb = d.get("sandbox", {})
    def _s(v):
        if isinstance(v, list):
            return ", ".join(str(x) for x in v)
        return str(v or "")
    artist = _s(meta.get("artist")) or _s(sb.get("performers")) or _s(sb.get("composers"))
    return {
        "partition": path.parts[len(CHOCO.parts)],
        "file": path.name,
        "title": _s(meta.get("title")).strip(),
        "artist": (artist or "").strip(),
        "year": _s(sb.get("release_date") or sb.get("year")),
        "type": sb.get("type", ""),
        "key": key,
        "seq": seq,
    }


def build(out: Path, root: Path = CHOCO, workers=2):
    files = [p for p in root.rglob("*.jams")]
    print(f"{len(files)} jams files", file=sys.stderr)
    with Pool(workers) as pool:
        rows = [r for r in pool.imap_unordered(_load_one, files, chunksize=200) if r]
    # de-duplicate same (title, artist) keeping the longest sequence
    best = {}
    for r in rows:
        k = (r["title"].lower(), r["artist"].lower())
        if not r["title"]:
            k = (r["file"], r["partition"])
        if k not in best or len(r["seq"]) > len(best[k]["seq"]):
            best[k] = r
    rows = list(best.values())
    print(f"{len(rows)} unique songs", file=sys.stderr)
    out.write_bytes(pickle.dumps(rows))
    return rows


def load(path: Path):
    return pickle.loads(Path(path).read_bytes())


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "out/choco_index.pkl"))
