///|
/// The original per-pixel depthwise loop (bounds test on every tap).
/// conv2d_depthwise must reproduce it bit for bit.
fn depthwise_reference(
  x : FixedArray[Float],
  w : FixedArray[Float],
  y : FixedArray[Float],
  n : Int32,
  c : Int32,
  in_sp : FixedArray[Int32],
  out_sp : FixedArray[Int32],
  kernel : FixedArray[Int32],
  strides : FixedArray[Int32],
  dil : FixedArray[Int32],
  pb : FixedArray[Int32],
) -> Unit {
  let ih = in_sp[0]
  let iw = in_sp[1]
  let oh = out_sp[0]
  let ow = out_sp[1]
  let kh = kernel[0]
  let kw = kernel[1]
  for img in 0..<n {
    for ch in 0..<c {
      let xb = (img * c + ch) * ih * iw
      let yb = (img * c + ch) * oh * ow
      let wb = ch * kh * kw
      for oy in 0..<oh {
        for ox in 0..<ow {
          let mut acc : Float = 0.0
          for ki in 0..<kh {
            let iy = oy * strides[0] - pb[0] + ki * dil[0]
            if iy >= 0 && iy < ih {
              for kj in 0..<kw {
                let ix = ox * strides[1] - pb[1] + kj * dil[1]
                if ix >= 0 && ix < iw {
                  acc = acc + w[wb + ki * kw + kj] * x[xb + iy * iw + ix]
                }
              }
            }
          }
          y[yb + oy * ow + ox] = acc
        }
      }
    }
  }
}

///|
test "depthwise fast path is bit-identical to the per-pixel loop" {
  // (h, w, kh, kw, stride, dilation, pad_top, pad_left, pad_bottom, pad_right)
  let cases = [
    (7, 7, 3, 3, 1, 1, 1, 1, 1, 1),
    (8, 9, 3, 3, 2, 1, 1, 1, 1, 1),
    (10, 6, 3, 3, 1, 2, 2, 2, 2, 2),
    (5, 5, 5, 5, 1, 1, 0, 0, 0, 0),
    (3, 3, 3, 3, 1, 1, 1, 1, 1, 1),
    (2, 2, 3, 3, 1, 1, 1, 1, 1, 1),
    (12, 11, 3, 1, 2, 1, 0, 2, 1, 0),
    (6, 13, 1, 3, 1, 3, 0, 3, 0, 3),
  ]
  for t, cs in cases {
    let (h, wd, kh, kw, s, d, pt, pl, pbm, pr) = cs
    let n = 2
    let c = 3
    let oh = (h + pt + pbm - ((kh - 1) * d + 1)) / s + 1
    let ow = (wd + pl + pr - ((kw - 1) * d + 1)) / s + 1
    let x = lcg_floats(10 * t + 1, n * c * h * wd)
    let w = lcg_floats(10 * t + 2, c * kh * kw)
    let expected = FixedArray::make(n * c * oh * ow, (7.0 : Float))
    let got = FixedArray::make(n * c * oh * ow, (7.0 : Float))
    let in_sp : FixedArray[Int32] = [h, wd]
    let out_sp : FixedArray[Int32] = [oh, ow]
    let kernel : FixedArray[Int32] = [kh, kw]
    let strides : FixedArray[Int32] = [s, s]
    let dil : FixedArray[Int32] = [d, d]
    let pb : FixedArray[Int32] = [pt, pl]
    depthwise_reference(
      x, w, expected, n, c, in_sp, out_sp, kernel, strides, dil, pb,
    )
    conv2d_depthwise(x, w, got, n, c, in_sp, out_sp, kernel, strides, dil, pb)
    for i in 0..<got.length() {
      assert_eq(
        got[i].reinterpret_as_uint(),
        expected[i].reinterpret_as_uint(),
        msg="case \{t}, element \{i}",
      )
    }
  }
}
