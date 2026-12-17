// Comparison harness: run one ONNX model with one engine and print the
// outputs, so bench/compare_matrixlt/run.py can compare engines in separate
// processes (a crash or hang in one engine cannot affect the others).
//
//   compare case  ENGINE MODEL.onnx IN0.raw [IN1.raw ...]
//   compare model ENGINE MODEL.onnx IN.raw RUNS
//
// ENGINE: ours | mt-scalar | mt-simd
// Inputs are "raw" tensors written by run.py:
//   "MTEN", int32 ONNX dtype, int32 rank, int64 dims[rank], little-endian data
// Output lines (tab-separated):
//   STATUS  OK | REJECTED | RUN_ERROR  <message>
//   OUT     <name> <onnx dtype> <dims, comma-separated> <base64 little-endian data>
//   TIME    <average ms> <best ms> <runs>          (model mode only)

///|
fn le32(b : Bytes, p : Int32) -> Int32 {
  b[p].to_int() |
  (b[p + 1].to_int() << 8) |
  (b[p + 2].to_int() << 16) |
  (b[p + 3].to_int() << 24)
}

///|
fn le64(b : Bytes, p : Int32) -> UInt64 {
  le32(b, p).reinterpret_as_uint().to_uint64() |
  (le32(b, p + 4).reinterpret_as_uint().to_uint64() << 32)
}

///|
/// A tensor read from a raw file: ONNX dtype code, shape, payload.
priv struct Raw {
  dtype : Int32
  dims : Array[Int32]
  data : Bytes
}

///|
fn read_raw(path : String) -> Raw raise {
  let b = @fileio.read_file(path)
  if b.length() < 12 ||
    b[0] != b'M' ||
    b[1] != b'T' ||
    b[2] != b'E' ||
    b[3] != b'N' {
    fail("\{path}: not a raw tensor file")
  }
  let dtype = le32(b, 4)
  let rank = le32(b, 8)
  let dims = Array::makei(rank, fn(i) { le64(b, 12 + 8 * i).to_int() })
  let off = 12 + 8 * rank
  let data = Bytes::makei(b.length() - off, fn(i) { b[off + i] })
  { dtype, dims, data, }
}

///|
fn count(dims : Array[Int32]) -> Int32 {
  dims.fold(init=1, fn(a, d) { a * d })
}

///|
fn f32_at(b : Bytes, i : Int32) -> Float {
  Float::reinterpret_from_uint(le32(b, 4 * i).reinterpret_as_uint())
}

///|
fn f64_at(b : Bytes, i : Int32) -> Double {
  le64(b, 8 * i).reinterpret_as_double()
}

// ------------------------------------------------------------ moon_onnx

///|
fn to_ours(r : Raw) -> @tensor.Tensor? raise {
  let n = count(r.dims)
  let shape = FixedArray::from_array(r.dims)
  let data : @tensor.Data? = match r.dtype {
    1 => Some(F32(FixedArray::makei(n, fn(i) { f32_at(r.data, i) })))
    11 => Some(F64(FixedArray::makei(n, fn(i) { f64_at(r.data, i) })))
    6 => Some(I32(FixedArray::makei(n, fn(i) { le32(r.data, 4 * i) })))
    7 =>
      Some(
        I64(
          FixedArray::makei(n, fn(i) {
            le64(r.data, 8 * i).reinterpret_as_int64()
          }),
        ),
      )
    2 => Some(U8(FixedArray::makei(n, fn(i) { r.data[i] })))
    9 => Some(Bool(FixedArray::makei(n, fn(i) { r.data[i] != b'\x00' })))
    _ => None
  }
  match data {
    Some(d) => Some(@tensor.Tensor::new(shape, d))
    None => None
  }
}

///|
fn ours_bytes(t : @tensor.Tensor) -> (Int32, Bytes) {
  let n = t.size()
  match t.data() {
    F32(a) =>
      (
        1,
        Bytes::makei(4 * n, fn(j) {
          (a[j / 4].reinterpret_as_uint() >> (8 * (j % 4))).to_byte()
        }),
      )
    F64(a) =>
      (
        11,
        Bytes::makei(8 * n, fn(j) {
          (a[j / 8].reinterpret_as_uint64() >> (8 * (j % 8))).to_byte()
        }),
      )
    I32(a) =>
      (
        6,
        Bytes::makei(4 * n, fn(j) {
          (a[j / 4].reinterpret_as_uint() >> (8 * (j % 4))).to_byte()
        }),
      )
    I64(a) =>
      (
        7,
        Bytes::makei(8 * n, fn(j) {
          (a[j / 8].reinterpret_as_uint64() >> (8 * (j % 8))).to_byte()
        }),
      )
    U8(a) => (2, Bytes::makei(n, fn(j) { a[j] }))
    Bool(a) =>
      (9, Bytes::makei(n, fn(j) { if a[j] { b'\x01' } else { b'\x00' } }))
  }
}

// ------------------------------------------------------------ matrixlt

///|
fn to_mt(r : Raw) -> @mt.Tensor? raise {
  let n = count(r.dims)
  let s = r.dims
  match r.dtype {
    1 =>
      Some(
        @mt.Tensor::from_f32(
          s,
          FixedArray::makei(n, fn(i) { f32_at(r.data, i) }),
        ),
      )
    11 =>
      Some(
        @mt.Tensor::from_f64(
          s,
          FixedArray::makei(n, fn(i) { f64_at(r.data, i) }),
        ),
      )
    6 =>
      Some(
        @mt.Tensor::from_i32(
          s,
          FixedArray::makei(n, fn(i) { le32(r.data, 4 * i) }),
        ),
      )
    7 =>
      Some(
        @mt.Tensor::from_i64(
          s,
          FixedArray::makei(n, fn(i) {
            le64(r.data, 8 * i).reinterpret_as_int64()
          }),
        ),
      )
    2 => Some(@mt.Tensor::from_u8(s, FixedArray::makei(n, fn(i) { r.data[i] })))
    3 => Some(@mt.Tensor::from_i8(s, FixedArray::makei(n, fn(i) { r.data[i] })))
    9 =>
      Some(
        @mt.Tensor::from_bool(
          s,
          FixedArray::makei(n, fn(i) { r.data[i] != b'\x00' }),
        ),
      )
    _ => None
  }
}

///|
fn mt_bytes(t : @mt.Tensor) -> (Int32, Bytes)? raise {
  let c = t.contiguous()
  match c.data {
    F32(a) =>
      Some(
        (
          1,
          Bytes::makei(4 * a.length(), fn(j) {
            (a[j / 4].reinterpret_as_uint() >> (8 * (j % 4))).to_byte()
          }),
        ),
      )
    F64(a) =>
      Some(
        (
          11,
          Bytes::makei(8 * a.length(), fn(j) {
            (a[j / 8].reinterpret_as_uint64() >> (8 * (j % 8))).to_byte()
          }),
        ),
      )
    I32(a) =>
      Some(
        (
          6,
          Bytes::makei(4 * a.length(), fn(j) {
            (a[j / 4].reinterpret_as_uint() >> (8 * (j % 4))).to_byte()
          }),
        ),
      )
    I64(a) =>
      Some(
        (
          7,
          Bytes::makei(8 * a.length(), fn(j) {
            (a[j / 8].reinterpret_as_uint64() >> (8 * (j % 8))).to_byte()
          }),
        ),
      )
    U8(a) => Some((2, Bytes::makei(a.length(), fn(j) { a[j] })))
    I8(a) => Some((3, Bytes::makei(a.length(), fn(j) { a[j] })))
    Bool(a) =>
      Some(
        (
          9,
          Bytes::makei(a.length(), fn(j) {
            if a[j] {
              b'\x01'
            } else {
              b'\x00'
            }
          }),
        ),
      )
  }
}

// ------------------------------------------------------------ driver

///|
fn print_out(
  name : String,
  dtype : Int32,
  dims : Array[Int32],
  data : Bytes,
) -> Unit {
  let d = dims.map(fn(x) { x.to_string() }).join(",")
  println("OUT\t\{name}\t\{dtype}\t\{d}\t\{@base64.encode(data[:])}")
}

///|
fn status(kind : String, msg : String) -> Unit {
  let one_line = msg
    .replace_all(old="\n", new=" ")
    .replace_all(old="\t", new=" ")
  println("STATUS\t\{kind}\t\{one_line}")
}

///|
fn now_ms() -> Double {
  @env.now().to_double()
}

///|
/// Graph input names (initializers excluded) and output names, from the model.
fn io_names(bytes : Bytes) -> (Array[String], Array[String]) raise {
  let m = @proto.decode_model(bytes[:])
  guard m.graph is Some(g) else { fail("model has no graph") }
  let inits = g.initializers.map(fn(t) { t.name })
  let ins = g.inputs
    .filter(fn(v) { !inits.contains(v.name) })
    .map(fn(v) { v.name })
  (ins, g.outputs.map(fn(v) { v.name }))
}

///|
fn run_case(
  engine : String,
  model_path : String,
  input_paths : Array[String],
  runs : Int32,
) -> Unit raise {
  let bytes = @fileio.read_file(model_path)
  let (in_names, out_names) = io_names(bytes)
  let raws = []
  for p in input_paths {
    raws.push(read_raw(p))
  }
  if engine == "ours" {
    let session = @runtime.Session::from_bytes(bytes) catch {
      e => {
        status("REJECTED", Show::to_string(e))
        return
      }
    }
    let feeds = []
    for i, r in raws {
      guard i < in_names.length() else { break }
      match to_ours(r) {
        Some(t) => feeds.push((in_names[i], t))
        None => {
          status("REJECTED", "input dtype \{r.dtype} not supported")
          return
        }
      }
    }
    let mut outs = []
    let mut total = 0.0
    let mut best = @double.infinity
    for _ in 0..<runs {
      let t0 = now_ms()
      outs = session.run(feeds) catch {
        e => {
          status("RUN_ERROR", Show::to_string(e))
          return
        }
      }
      let d = now_ms() - t0
      total = total + d
      if d < best {
        best = d
      }
    }
    status("OK", "")
    for o in outs {
      let (dt, data) = ours_bytes(o.1)
      print_out(o.0, dt, Array::from_fixed_array(o.1.shape()), data)
    }
    if runs > 1 {
      println("TIME\t\{total / runs.to_double()}\t\{best}\t\{runs}")
    }
  } else {
    let backend = if engine == "mt-simd" {
      @session.Simd
    } else {
      @session.Scalar
    }
    let session = @onnx.session_from_bytes(bytes, backend~) catch {
      e => {
        status("REJECTED", Show::to_string(e))
        return
      }
    }
    let feeds : Map[String, @mt.Tensor] = Map([])
    for i, r in raws {
      guard i < in_names.length() else { break }
      match (to_mt(r) catch { _ => None }) {
        Some(t) => feeds[in_names[i]] = t
        None => {
          status("REJECTED", "input dtype \{r.dtype} not supported")
          return
        }
      }
    }
    let mut outs : Map[String, @mt.Tensor] = Map([])
    let mut total = 0.0
    let mut best = @double.infinity
    for _ in 0..<runs {
      let t0 = now_ms()
      outs = session.run(feeds) catch {
        e => {
          status("RUN_ERROR", Show::to_string(e))
          return
        }
      }
      let d = now_ms() - t0
      total = total + d
      if d < best {
        best = d
      }
    }
    status("OK", "")
    for name in out_names {
      match outs.get(name) {
        None => println("OUT\t\{name}\tMISSING\t\t")
        Some(t) =>
          match (mt_bytes(t) catch { _ => None }) {
            Some((dt, data)) => print_out(name, dt, t.shape(), data)
            None => println("OUT\t\{name}\tUNREADABLE\t\t")
          }
      }
    }
    if runs > 1 {
      println("TIME\t\{total / runs.to_double()}\t\{best}\t\{runs}")
    }
  }
}

///|
fn main {
  let args = @env.args()
  // on js, args[1] is the script path
  let mut a = 1
  if args.length() > 1 && args[1].has_suffix(".js") {
    a = 2
  }
  let rest = args[a:].to_owned()
  let result = try {
    match rest {
      ["case", engine, model, .. inputs] =>
        run_case(engine, model, inputs.to_owned(), 1)
      ["model", engine, model, input, runs] =>
        run_case(engine, model, [input], @string.parse_int(runs) + 1)
      _ =>
        fail(
          "usage: compare case ENGINE MODEL IN... | compare model ENGINE MODEL IN RUNS",
        )
    }
    ""
  } catch {
    e => Show::to_string(e)
  }
  if result != "" {
    status("HARNESS_ERROR", result)
  }
}
