///|
/// The plain triple loop: C[i, j] += sum over p = 0..k-1 of A[i, p] * B[p, j],
/// accumulated in increasing p. sgemm_acc must reproduce it bit for bit.
fn sgemm_reference(
  m : Int32,
  n : Int32,
  k : Int32,
  a : FixedArray[Float],
  a_off : Int32,
  b : FixedArray[Float],
  b_off : Int32,
  c : FixedArray[Float],
  c_off : Int32,
) -> Unit {
  for i in 0..<m {
    for j in 0..<n {
      let mut acc = c[c_off + i * n + j]
      for p in 0..<k {
        acc = acc + a[a_off + i * k + p] * b[b_off + p * n + j]
      }
      c[c_off + i * n + j] = acc
    }
  }
}

///|
/// Deterministic pseudo-random floats in [-1, 1) with varied exponents, so
/// rounding differences would show up.
fn lcg_floats(seed : Int32, len : Int32) -> FixedArray[Float] {
  let mut s = seed.reinterpret_as_uint()
  FixedArray::makei(len, fn(_) {
    s = s * 1664525 + 1013904223
    let mant = (s >> 8).reinterpret_as_int().to_double() / 16777216.0
    let scale = [1.0, 0.001, 37.5, 0.25][(s & 3).reinterpret_as_int()]
    Float::from_double((mant * 2.0 - 1.0) * scale)
  })
}

///|
test "sgemm_acc is bit-identical to the reference triple loop" {
  // (m, n, k): rows not a multiple of 4, k crossing the 128 block, tiny and empty shapes
  let shapes = [
    (1, 1, 1),
    (3, 5, 7),
    (4, 4, 4),
    (5, 17, 130),
    (7, 3, 257),
    (8, 33, 128),
    (13, 9, 300),
    (64, 49, 576),
    (0, 4, 4),
    (4, 0, 4),
    (4, 4, 0),
  ]
  for t, sh in shapes {
    let (m, n, k) = sh
    let a_off = 3
    let b_off = 5
    let c_off = 2
    let a = lcg_floats(t * 3 + 1, a_off + m * k + 1)
    let b = lcg_floats(t * 3 + 2, b_off + k * n + 1)
    let c0 = lcg_floats(t * 3 + 3, c_off + m * n + 1)
    let expected = FixedArray::makei(c0.length(), fn(i) { c0[i] })
    let got = FixedArray::makei(c0.length(), fn(i) { c0[i] })
    sgemm_reference(m, n, k, a, a_off, b, b_off, expected, c_off)
    sgemm_acc(m, n, k, a, a_off, b, b_off, got, c_off)
    for i in 0..<got.length() {
      assert_eq(
        got[i].reinterpret_as_uint(),
        expected[i].reinterpret_as_uint(),
        msg="shape \{m}x\{n}x\{k}, element \{i}",
      )
    }
  }
}
