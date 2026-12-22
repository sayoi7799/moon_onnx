// Usage: moon run fuzz/runner --target T --release -- DIR [START [COUNT]]
//
// DIR/cases.txt lists case numbers, one per line. Case i lives in
// DIR/case_i/: model.onnx, meta.txt ("in NAME" / "out NAME" lines, in
// order) and input_k.pb / output_k.pb (onnxruntime's outputs). For every
// case from position START (default 0), at most COUNT cases (default all),
// prints
//   START i
//   RESULT i ok
//   RESULT i mismatch <output name>: <first difference>
//   RESULT i error <message>          (moon_onnx raised an error)
// so that the caller can tell which case crashed the process, if one does.

///|
fn main {
  let args = @env.args()
  let mut a = 1
  if args.length() > 1 &&
    (
      args[1].has_suffix(".js") ||
      args[1].has_suffix(".cjs") ||
      args[1].has_suffix(".mjs")
    ) {
    a = 2
  }
  if args.length() <= a {
    println("usage: runner DIR [START [COUNT]]")
    return
  }
  let dir = args[a]
  let start = if args.length() > a + 1 {
    @string.parse_int(args[a + 1]) catch {
      _ => 0
    }
  } else {
    0
  }
  let count = if args.length() > a + 2 {
    @string.parse_int(args[a + 2]) catch {
      _ => -1
    }
  } else {
    -1
  }
  let cases = read_text("\{dir}/cases.txt")
    .split("\n")
    .map(fn(l) { l.trim().to_owned() })
    .filter(fn(l) { l != "" })
    .to_array()
  let mut done = 0
  for pos in start..<cases.length() {
    if count >= 0 && done >= count {
      break
    }
    let id = cases[pos]
    println("START \{id}")
    println("RESULT \{id} \{run_case("\{dir}/case_\{id}")}")
    done += 1
  }
}

///|
fn read_text(path : String) -> String {
  @utf8.decode(@fileio.read_file(path)[:]) catch {
    _ => ""
  }
}

///|
fn run_case(dir : String) -> String {
  try {
    let ins = []
    let outs = []
    for line in read_text("\{dir}/meta.txt").split("\n") {
      let l = line.trim()
      if l.has_prefix("in ") {
        ins.push(l[3:].to_owned())
      } else if l.has_prefix("out ") {
        outs.push(l[4:].to_owned())
      }
    }
    let session = @runtime.Session::from_bytes(
      @fileio.read_file("\{dir}/model.onnx"),
    )
    let feeds = ins.mapi(fn(k, name) raise {
      (
        name,
        @tensor.from_proto_bytes(@fileio.read_file("\{dir}/input_\{k}.pb")[:]),
      )
    })
    let got = session.run(feeds)
    for k, name in outs {
      let want = @tensor.from_proto_bytes(
        @fileio.read_file("\{dir}/output_\{k}.pb")[:],
      )
      let mut found = false
      for pair in got {
        if pair.0 == name {
          found = true
          match @check.compare(pair.1, want) {
            Some(d) => return "mismatch \{name}: \{d}"
            None => ()
          }
        }
      }
      if !found {
        return "mismatch \{name}: output missing"
      }
    }
    "ok"
  } catch {
    e => "error \{e}".replace_all(old="\n", new=" ")
  }
}
