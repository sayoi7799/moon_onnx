#!/usr/bin/env bash
# Check the version of sayoi7799/moon_onnx published on mooncakes.io from a
# fresh project, exactly as a user would install it:
#   bash scripts/verify_published.sh            # latest published version
#   bash scripts/verify_published.sh 0.1.1      # a specific version
#
# 1. `moon new` + `moon add sayoi7799/moon_onnx[@VERSION]` in a temp dir;
# 2. the "Minimal example" code blocks are taken from README.md (so the README
#    example is the one being tested), built and run on native, wasm-gc and js;
# 3. the downloaded package must contain THIRD_PARTY_NOTICES.md and the
#    LICENSES/ texts.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SPEC="sayoi7799/moon_onnx${1:+@$1}"
PY=$(command -v python3 || command -v python)
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
moon new app >/dev/null
cd app
moon update >/dev/null
moon add "$SPEC"
version=$(grep -o 'sayoi7799/moon_onnx@[0-9.]*' moon.mod | head -1)
echo "installed $version"

# README "Minimal example": first moonbit block = moon.pkg, second = main.mbt
"$PY" "$REPO/scripts/extract_readme_example.py" "$REPO/README.md" cmd/main
cp "$REPO/testdata/models/mnist-12.onnx" .

status=0
expected=$(printf 'input  Input3: float32[1,1,28,28]\noutput 10 scores')
for target in native wasm-gc js; do
  out=$(moon run cmd/main --target "$target" 2>&1 | grep -E '^(input|output|error)' || true)
  if [ "$out" = "$expected" ]; then
    echo "ok   $target"
  else
    echo "FAIL $target: $out"
    status=1
  fi
done

pkg=.mooncakes/sayoi7799/moon_onnx
for f in THIRD_PARTY_NOTICES.md LICENSES/MIT-CNTK.txt LICENSES/Apache-2.0.txt \
         LICENSES/ONNX-NOTICE.txt LICENSES/scikit-image-LICENSE.txt; do
  if [ -s "$pkg/$f" ]; then
    echo "ok   package contains $f"
  else
    echo "FAIL package lacks $f"
    status=1
  fi
done
exit $status
