#!/usr/bin/env bash
# Assemble the browser demo into _site/ (served as static files).
# Needs the SqueezeNet model from scripts/fetch_models.py.
#   bash scripts/build_web.sh && python -m http.server -d _site 8000
set -euo pipefail
cd "$(dirname "$0")/.."
moon build web/demo --target wasm-gc --release
rm -rf _site
mkdir -p _site/models _site/samples _site/LICENSES
cp web/index.html web/moon_onnx.js web/synset.txt _site/
cp web/samples/*.jpg _site/samples/
cp _build/wasm-gc/release/build/web/demo/demo.wasm _site/
cp testdata/models/mnist-12.onnx _site/models/
cp .cache/models/squeezenet1.1-7.onnx _site/models/
# semantic search: all-MiniLM-L6-v2 (Apache-2.0, 90 MB), its BERT vocab and
# the built-in sentences (written for this project)
cp .cache/models/all-MiniLM-L6-v2.onnx _site/models/
cp testdata/text/vocab.txt _site/models/vocab.txt
cp web/sentences.txt _site/

# License notices travel with the third-party models, labels and photos
# (see THIRD_PARTY_NOTICES.md). The HTML copy is the same text with a UTF-8
# charset, because static hosts serve .md files without one.
cp THIRD_PARTY_NOTICES.md _site/
cp LICENSES/* _site/LICENSES/
python scripts/notices_html.py THIRD_PARTY_NOTICES.md _site/third-party-notices.html
for f in THIRD_PARTY_NOTICES.md third-party-notices.html \
         LICENSES/MIT-CNTK.txt LICENSES/Apache-2.0.txt LICENSES/MIT-Microsoft-unilm.txt \
         LICENSES/ONNX-NOTICE.txt LICENSES/scikit-image-LICENSE.txt; do
  [ -s "_site/$f" ] || { echo "missing _site/$f" >&2; exit 1; }
done
for link in third-party-notices.html THIRD_PARTY_NOTICES.md LICENSES/MIT-CNTK.txt LICENSES/Apache-2.0.txt LICENSES/MIT-Microsoft-unilm.txt; do
  grep -q "href=\"$link\"" _site/index.html || { echo "index.html lacks a link to $link" >&2; exit 1; }
done
echo "site ready in _site/ ($(du -sh _site | cut -f1))"
