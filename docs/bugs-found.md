# Bugs found during development

Every real bug found while developing moon_onnx: what went wrong, how it was
found, the cause, and the commit that fixed it. Newest first.

The six entries below were found by the differential tests
(`scripts/fuzz_ops.py`, README section "Differential testing"). Each graph
named here is kept as a regression test in `tests/fuzz` (list in
`scripts/fuzz_regressions.txt`); before its fix was applied, that test
failed, and it passes since. Graph numbers are those of the generator at
the time of the find; later generator changes renumber the random graphs.

## Slice with a negative step on an empty axis

- **Symptom.** Slicing a size-0 axis with a negative step gave length 1
  instead of 0: a wrong output shape (`[0,0,1]` vs onnxruntime's
  `[0,0,0]`), and in other graphs an out-of-bounds read that killed the
  native test process (exit code `0xc0000409`).
- **Found by.** Differential tests, seed 1, graphs 3047 (shape) and 2373
  (crash; the runner reran the case alone to identify it). Regressions
  `slice_negative_step_empty_dim` and `slice_negative_step_empty_dim_crash`.
- **Cause.** With step < 0 the element count was computed from the clamped
  start and end. On an empty axis both clamp to -1 and the formula gave 1.
- **Fix.** fd99135 (`ops: Slice with a negative step on a size-0 axis gives
  length 0`).

## Clip without bounds let infinities through

- **Symptom.** `Clip(x)` with no min/max returned -inf and +inf unchanged;
  onnxruntime returns -3.4028235e38 and 3.4028235e38.
- **Found by.** Differential tests, seed 2, graph 3326 (and default seed,
  graph 214, with an earlier version of the generator). Regression
  `clip_default_bounds_infinity`.
- **Cause.** Absent bounds defaulted to ±infinity. The spec says
  `numeric_limits::lowest()` and `numeric_limits::max()`, which are finite
  for floating-point types.
- **Fix.** 6064a5d (`ops: Clip without bounds clips infinities to the finite
  range`).

## Integer Clip with min > max

- **Symptom.** For int32, int64 and uint8, `Clip` with min > max returned
  min (e.g. 237 where onnxruntime gives 229); float Clip returned max.
- **Found by.** Differential tests, default seed, graphs 207, 252 and 276.
  Regression `clip_int_min_above_max`.
- **Cause.** The integer kernels tested `v < min` first and returned min,
  so max was never applied. onnxruntime and onnx.reference clamp to min and
  then to max (result: max), as the float kernel already did.
- **Fix.** 4531dd8 (`ops: integer Clip with min > max returns max, like
  float Clip`).

## BatchNormalization rejected float64

- **Symptom.** A float64 BatchNormalization failed with "input 0 has type
  float64; supported: float32", although the README's operator table lists
  float32 and float64.
- **Found by.** Differential tests, default seed, graphs 42 and 231 (63 of
  the 10,000 graphs of seed 1). Regression `batchnorm_float64`.
- **Cause.** The kernel was written for float32 only and the type check
  matched it; the README entry was wrong about the implementation.
- **Fix.** 4f2e618 (`ops: BatchNormalization accepts float64`).

## MaxPool window lying entirely in the padding

- **Symptom.** A MaxPool window that covers only padding (large pads with
  dilation or stride) gave -inf; onnxruntime gives -3.4028235e38.
- **Found by.** Differential tests, seed 1, graph 5972. Regression
  `maxpool_window_only_padding`.
- **Cause.** The maximum started from -inf. The spec does not define the
  result for an empty window; onnxruntime starts from
  `numeric_limits::lowest()`. Not a spec violation strictly speaking, but
  a disagreement with the reference runtime, so moon_onnx now follows
  onnxruntime (generic path and the 2-D float fast path).
- **Fix.** 615fe26 (`ops: MaxPool windows that hold only padding give
  lowest(), as onnxruntime`).

## Pooling kernel wider than the padded input

- **Symptom.** MaxPool and AveragePool failed with "input spatial size 1
  (padded 1) is smaller than the kernel extent 2" when the kernel was wider
  than the padded input. onnxruntime runs such graphs.
- **Found by.** Differential tests, default seed, graphs 27, 78, 144, 158
  and 294 of the first 300 (48 of the 10,000 graphs of seed 1). Regressions
  `pool_kernel_wider_than_input_maxpool` and
  `pool_kernel_wider_than_input_averagepool`.
- **Cause.** An explicit check rejected a negative span. The spec's output
  size, `floor((in + pads - extent) / stride) + 1`, is then 0, or 1 in ceil
  mode, and needs floor/ceil division of a negative number, which MoonBit's
  `/` (truncating) did not give.
- **Fix.** db31ea4 (`ops: allow pooling kernels wider than the padded
  input`).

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
