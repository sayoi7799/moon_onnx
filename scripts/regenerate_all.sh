#!/usr/bin/env bash
# Regenerate every generated test file from scratch with the pinned onnx /
# onnxruntime (scripts/requirements.txt), then compare with the repository:
#   bash scripts/regenerate_all.sh            # uses $PYTHON or python
# Exits non-zero if anything differs beyond the allowed tolerance
# (see scripts/compare_regenerated.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

$PY scripts/fetch_test_data.py
$PY scripts/fetch_models.py
$PY scripts/gen_op_schemas.py
$PY scripts/gen_proto_fixtures.py
$PY scripts/gen_tensor_fixtures.py
$PY scripts/gen_node_tests.py
$PY scripts/gen_model_tests.py
$PY scripts/gen_text_model_tests.py
$PY scripts/gen_edge_fixtures.py
$PY scripts/gen_text_tables.py
$PY scripts/gen_tokenizer_fixtures.py
$PY scripts/gen_samples.py
$PY scripts/fuzz_ops.py --regenerate-regressions
# generated .mbt files are committed after `moon fmt`
moon fmt
$PY scripts/compare_regenerated.py
