#!/usr/bin/env bash
# Assemble the browser demo into _site/ (served as static files).
# Needs the SqueezeNet model from scripts/fetch_models.py.
#   bash scripts/build_web.sh && python -m http.server -d _site 8000
set -euo pipefail
cd "$(dirname "$0")/.."
moon build web/demo --target wasm-gc --release
rm -rf _site
mkdir -p _site/models _site/samples
cp web/index.html web/moon_onnx.js web/synset.txt _site/
cp web/samples/*.jpg _site/samples/
cp _build/wasm-gc/release/build/web/demo/demo.wasm _site/
cp testdata/models/mnist-12.onnx _site/models/
cp .cache/models/squeezenet1.1-7.onnx _site/models/
echo "site ready in _site/ ($(du -sh _site | cut -f1))"
