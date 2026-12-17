# Bugs found during development

Every real bug found while developing moon_onnx: what went wrong, how it was
found, the cause, and the commit that fixed it. Newest first.

## Folded BatchNormalization missing from `operators()`

- **Symptom.** After Conv + BatchNormalization folding, `Session::operators()`
  no longer listed `BatchNormalization-7` for ResNet-18, so the CLI's
  `operators` line and the demo's model info lost it. The graph still uses
  the operator; only its execution changed.
- **Found by.** Not by a test: by comparing the CLI output with the sample
  output in the README while updating the speed numbers. Covered since by
  the edge test "a folded BatchNormalization is still listed among the
  operators" (`tests/edge/edge_wbtest.mbt`).
- **Cause.** `Model::operators` was built from the executed steps, and the
  folding pass removes the BatchNormalization node before steps are created.
- **Fix.** 3d716d4 (`graph: list folded BatchNormalization nodes in
  operators()`): the pass returns the labels of the nodes it removed and
  `operators()` merges them in.
