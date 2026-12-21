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

///|
test "2-D pooling fast path matches the generic N-d loop" {
  // (h, w, kh, kw, stride, dilation, pads [t, l, b, r], auto_pad, ceil_mode)
  let cases : Array[
    (Int32, Int32, Int32, Int32, Int32, Int32, FixedArray[Int32], String, Bool),
  ] = [
    (8, 8, 3, 3, 2, 1, [0, 0, 0, 0], "NOTSET", false),
    (7, 9, 3, 3, 2, 1, [1, 1, 1, 1], "NOTSET", true),
    (13, 13, 3, 3, 2, 1, [0, 0, 0, 0], "NOTSET", true),
    (6, 5, 2, 3, 1, 2, [1, 0, 2, 1], "NOTSET", false),
    (5, 7, 3, 2, 3, 1, [0, 0, 0, 0], "SAME_UPPER", false),
    (5, 7, 4, 4, 2, 1, [0, 0, 0, 0], "SAME_LOWER", false),
    (4, 4, 5, 5, 1, 1, [2, 2, 2, 2], "NOTSET", false),
  ]
  for t, cs in cases {
    let (h, wd, kh, kw, s, d, pads, auto_pad, ceil_mode) = cs
    let win = {
      kernel: [kh, kw],
      strides: [s, s],
      dilations: [d, d],
      pads,
      auto_pad,
      ceil_mode,
    }
    let data = lcg_floats(20 * t + 1, 2 * 3 * h * wd)
    // exact ties and a NaN exercise the first-maximum and NaN rules
    data[1] = data[0]
    data[5] = data[4]
    // plane 2: first two rows are one large value, so windows there have tied maxima
    for i in 0..<(2 * wd) {
      data[2 * h * wd + i] = 50.0
    }
    if t % 2 == 1 {
      data[h * wd + 2] = @float.not_a_number
    }
    let x = @tensor.Tensor::new([2, 3, h, wd], F32(data))
    for mode in ["max", "avg"] {
      for include_pad in [false, true] {
        for col_major in [false, true] {
          let fast = pool(x, win, mode, include_pad, col_major)
          let slow = pool(
            x,
            win,
            mode,
            include_pad,
            col_major,
            allow_fast=false,
          )
          let label = "case \{t} \{mode} pad=\{include_pad} cm=\{col_major}"
          assert_eq(
            Array::from_fixed_array(fast[0].shape()),
            Array::from_fixed_array(slow[0].shape()),
            msg=label,
          )
          let a = fast[0].to_f32_array()
          let b = slow[0].to_f32_array()
          for i in 0..<a.length() {
            // all NaNs are the same NaN for this comparison
            let same = (a[i].is_nan() && b[i].is_nan()) ||
              a[i].reinterpret_as_uint() == b[i].reinterpret_as_uint()
            assert_true(same, msg="\{label}, element \{i}: \{a[i]} vs \{b[i]}")
          }
          if mode == "max" {
            assert_eq(
              Array::from_fixed_array(fast[1].to_i64_array()),
              Array::from_fixed_array(slow[1].to_i64_array()),
              msg=label,
            )
          }
        }
      }
    }
  }
}

///|
/// The original im2col loop (bounds test per element).
fn im2col_reference(
  x : FixedArray[Float],
  x_off : Int32,
  channels : Int32,
  in_sp : FixedArray[Int32],
  out_sp : FixedArray[Int32],
  kernel : FixedArray[Int32],
  strides : FixedArray[Int32],
  dil : FixedArray[Int32],
  pb : FixedArray[Int32],
  col : FixedArray[Float],
) -> Unit {
  let ih = in_sp[0]
  let iw = in_sp[1]
  let oh = out_sp[0]
  let ow = out_sp[1]
  let mut row = 0
  for ci in 0..<channels {
    let cbase = x_off + ci * ih * iw
    for ki in 0..<kernel[0] {
      for kj in 0..<kernel[1] {
        for y in 0..<oh {
          let iy = y * strides[0] - pb[0] + ki * dil[0]
          for xo in 0..<ow {
            let ix = xo * strides[1] - pb[1] + kj * dil[1]
            col[row * oh * ow + y * ow + xo] = if iy < 0 ||
              iy >= ih ||
              ix < 0 ||
              ix >= iw {
              0.0
            } else {
              x[cbase + iy * iw + ix]
            }
          }
        }
        row += 1
      }
    }
  }
}

///|
test "im2col_2d matches the per-element loop" {
  // (h, w, kh, kw, stride_h, stride_w, dilation, pad_top, pad_left)
  let cases = [
    (7, 7, 3, 3, 1, 1, 1, 1, 1),
    (8, 9, 3, 3, 2, 2, 1, 1, 1),
    (9, 9, 7, 7, 2, 2, 1, 3, 3),
    (6, 10, 3, 3, 1, 3, 2, 2, 2),
    (2, 2, 3, 3, 1, 1, 1, 1, 1),
    (5, 4, 1, 5, 1, 1, 1, 0, 4),
  ]
  for t, cs in cases {
    let (h, wd, kh, kw, s0, s1, d, p0, p1) = cs
    let ch = 3
    let oh = (h + 2 * p0 - ((kh - 1) * d + 1)) / s0 + 1
    let ow = (wd + 2 * p1 - ((kw - 1) * d + 1)) / s1 + 1
    let x_off = 4
    let x = lcg_floats(30 * t + 1, x_off + ch * h * wd)
    let len = ch * kh * kw * oh * ow
    // got starts as garbage (as a reused scratch buffer would) and is longer
    let expected = FixedArray::make(len, (0.0 : Float))
    let got = lcg_floats(30 * t + 2, len + 9)
    let in_sp : FixedArray[Int32] = [h, wd]
    let out_sp : FixedArray[Int32] = [oh, ow]
    let kernel : FixedArray[Int32] = [kh, kw]
    let strides : FixedArray[Int32] = [s0, s1]
    let dil : FixedArray[Int32] = [d, d]
    let pb : FixedArray[Int32] = [p0, p1]
    im2col_reference(
      x, x_off, ch, in_sp, out_sp, kernel, strides, dil, pb, expected,
    )
    im2col_2d(x, x_off, ch, in_sp, out_sp, kernel, strides, dil, pb, got)
    for i in 0..<len {
      assert_eq(
        got[i].reinterpret_as_uint(),
        expected[i].reinterpret_as_uint(),
        msg="case \{t}, element \{i}",
      )
    }
  }
}

///|
test "clamp_f32 matches the Relu and Clip expressions" {
  let specials : Array[Float] = [
    0.0, -0.0, 1.0, -1.0, 5.9, 6.0, 6.1, -7.5, @float.infinity, @float.neg_infinity,
    @float.not_a_number, 1.0e-40, -1.0e-40,
  ]
  let a = FixedArray::makei(specials.length() + 50, fn(i) {
    if i < specials.length() {
      specials[i]
    } else {
      lcg_floats(99, 50)[i - specials.length()] * 10.0
    }
  })
  let bits = fn(v : Float) {
    if v.is_nan() {
      0x7fc00000U
    } else {
      v.reinterpret_as_uint()
    }
  }
  let relu = clamp_f32(a, 0.0, @float.infinity)
  let clip = clamp_f32(a, 0.0, 6.0)
  for i in 0..<a.length() {
    let v = a[i]
    let r : Float = if v < 0.0 { 0.0 } else { v }
    let v1 : Float = if v < 0.0 { 0.0 } else { v }
    let c : Float = if v1 > 6.0 { 6.0 } else { v1 }
    assert_eq(bits(relu[i]), bits(r), msg="relu \{v}")
    assert_eq(bits(clip[i]), bits(c), msg="clip \{v}")
  }
}
