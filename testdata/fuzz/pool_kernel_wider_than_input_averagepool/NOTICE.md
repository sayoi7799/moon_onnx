# Notice for files in this directory

`model.onnx` and the `input_*.pb` tensors are this project's own data:
a random graph and random inputs made by `scripts/fuzz_ops.py` with a fixed
seed (see `scripts/fuzz_regressions.txt`). No third-party material.
The expected outputs in `testdata/expected/fuzz/` come from onnxruntime 1.31.1.
See [`../../../THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md), section 9.
