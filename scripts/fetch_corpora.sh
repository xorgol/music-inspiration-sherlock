#!/usr/bin/env bash
# Download the open reference corpora and the vocal-separation model.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p corpora models
[ -d corpora/choco ] || git clone --depth 1 https://github.com/smashub/choco.git corpora/choco
[ -d corpora/OpenEWLD ] || git clone --depth 1 https://github.com/00sapo/OpenEWLD.git corpora/OpenEWLD
[ -f models/UVR-MDX-NET-Voc_FT.onnx ] || curl -L -o models/UVR-MDX-NET-Voc_FT.onnx \
  https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx
python3 -m sherlock.corpus out/choco_index.pkl
python3 -m sherlock.melody_corpus out/melody_corpus.pkl
