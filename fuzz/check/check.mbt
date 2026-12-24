// Comparison of a moon_onnx output with onnxruntime's, used by the
// differential-test runner (fuzz/runner) and the regression tests
// (tests/fuzz).

///|
/// Absolute and relative tolerance for floating-point outputs, the same as
/// the whole-model tests.
pub let atol : Double = 1.0e-4

///|
pub let rtol : Double = 1.0e-3

///|
/// None if `got` matches `want`, otherwise a short description of the first
/// difference. dtype and shape must be identical; integers and booleans must
/// be equal; floats must agree within atol + rtol * |want|, with NaN only
/// where onnxruntime has NaN and infinities of the same sign.
pub fn compare(got : @tensor.Tensor, want : @tensor.Tensor) -> String? {
  if got.dtype() != want.dtype() {
    return Some("dtype \{got.dtype()} vs \{want.dtype()}")
  }
  if !@tensor.shapes_equal(got.shape(), want.shape()) {
    return Some(
      "shape \{@tensor.shape_to_string(got.shape())} vs \{@tensor.shape_to_string(want.shape())}",
    )
  }
  match (got.data(), want.data()) {
    (F32(a), F32(b)) =>
      compare_floats(a.length(), fn(i) { a[i].to_double() }, fn(i) {
        b[i].to_double()
      })
    (F64(a), F64(b)) =>
      compare_floats(a.length(), fn(i) { a[i] }, fn(i) { b[i] })
    (I32(a), I32(b)) =>
      compare_exact(a.length(), fn(i) { a[i] == b[i] }, fn(i) {
        "\{a[i]} vs \{b[i]}"
      })
    (I64(a), I64(b)) =>
      compare_exact(a.length(), fn(i) { a[i] == b[i] }, fn(i) {
        "\{a[i]} vs \{b[i]}"
      })
    (U8(a), U8(b)) =>
      compare_exact(a.length(), fn(i) { a[i] == b[i] }, fn(i) {
        "\{a[i]} vs \{b[i]}"
      })
    (Bool(a), Bool(b)) =>
      compare_exact(a.length(), fn(i) { a[i] == b[i] }, fn(i) {
        "\{a[i]} vs \{b[i]}"
      })
    _ => Some("data kinds differ")
  }
}

///|
fn compare_exact(
  n : Int32,
  same : (Int32) -> Bool,
  show : (Int32) -> String,
) -> String? {
  for i in 0..<n {
    if !same(i) {
      return Some("element \{i}: \{show(i)}")
    }
  }
  None
}

///|
fn compare_floats(
  n : Int32,
  got : (Int32) -> Double,
  want : (Int32) -> Double,
) -> String? {
  for i in 0..<n {
    let g = got(i)
    let w = want(i)
    let ok = if w.is_nan() {
      g.is_nan()
    } else if w.is_inf() {
      g == w
    } else {
      !g.is_nan() && !g.is_inf() && (g - w).abs() <= atol + rtol * w.abs()
    }
    if !ok {
      return Some("element \{i}: \{g} vs \{w}")
    }
  }
  None
}
