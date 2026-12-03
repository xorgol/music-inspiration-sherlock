#!/usr/bin/env bash
# Download the open reference corpora and the separation models.
#   --no-instruments  skip the 285 MB Demucs model (then run the CLI with --stems 0)
set -euo pipefail
INSTRUMENTS=1; [ "${1:-}" = "--no-instruments" ] && INSTRUMENTS=0
cd "$(dirname "$0")/.."
mkdir -p corpora models
[ -d corpora/choco ] || git clone --depth 1 https://github.com/smashub/choco.git corpora/choco
[ -d corpora/OpenEWLD ] || git clone --depth 1 https://github.com/00sapo/OpenEWLD.git corpora/OpenEWLD
[ -f models/UVR-MDX-NET-Voc_FT.onnx ] || curl -L -o models/UVR-MDX-NET-Voc_FT.onnx \
  https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx
# Demucs v4 htdemucs_6s (MIT), single-file ONNX export by kramp, pinned to a revision and checked
DEMUCS_REV=0c850a01007f48d94900b21b49a0d0ae1a17239f
DEMUCS_SHA256=a3f5050696cda4b2344d465123acb21ee699dad7d0634dba1d282497a04ac86a
if [ "$INSTRUMENTS" = 1 ] && [ ! -f models/htdemucs_6s.onnx ]; then
  curl -L -o models/htdemucs_6s.onnx.part \
    "https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx/resolve/$DEMUCS_REV/htdemucs_6s.onnx"
  echo "$DEMUCS_SHA256  models/htdemucs_6s.onnx.part" | shasum -a 256 -c -
  mv models/htdemucs_6s.onnx.part models/htdemucs_6s.onnx
fi
python3 -m sherlock.corpus out/choco_index.pkl
python3 -m sherlock.melody_corpus out/melody_corpus.pkl
