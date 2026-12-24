// Every graph that exposed a bug in the differential tests
// (scripts/fuzz_ops.py) stays here once fixed: model and inputs in
// testdata/fuzz/NAME/, onnxruntime's outputs in testdata/expected/fuzz/NAME/.

///|
fn run_regression(name : String) -> String? raise {
  let dir = "testdata/fuzz/\{name}"
  let ins = []
  let outs = []
  for line in @utf8.decode(@fileio.read_file("\{dir}/meta.txt")[:]).split("\n") {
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
  let feeds = ins.mapi(fn(k, n) raise {
    (n, @tensor.from_proto_bytes(@fileio.read_file("\{dir}/input_\{k}.pb")[:]))
  })
  let got = session.run(feeds)
  for k, n in outs {
    let want = @tensor.from_proto_bytes(
      @fileio.read_file("testdata/expected/fuzz/\{name}/output_\{k}.pb")[:],
    )
    match got.search_by(fn(p) { p.0 == n }) {
      Some(i) =>
        match @check.compare(got[i].1, want) {
          Some(d) => return Some("\{n}: \{d}")
          None => ()
        }
      None => return Some("\{n}: missing")
    }
  }
  None
}

///|
test "regression graphs from the differential tests" {
  let failures = []
  for entry in fuzz_regressions {
    let (name, reason) = entry
    let r = run_regression(name) catch { e => Some(Show::to_string(e)) }
    if r is Some(d) {
      failures.push("\{name} (\{reason}): \{d}")
    }
  }
  println(
    "FUZZ-REGRESSIONS \{fuzz_regressions.length()} graphs, \{failures.length()} failed",
  )
  assert_true(failures.is_empty(), msg=failures.join("\n"))
}
