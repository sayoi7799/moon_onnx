// The demo only runs as wasm-gc in a browser; on other backends the host
// functions do not exist, so they fail loudly if ever called.

///|
fn host_byte(_i : Int32) -> Int32 {
  abort("the browser demo host is only available on wasm-gc")
}

///|
fn host_input(_i : Int32) -> Double {
  abort("the browser demo host is only available on wasm-gc")
}

///|
fn host_output(_i : Int32, _v : Double) -> Unit {
  abort("the browser demo host is only available on wasm-gc")
}

///|
fn host_char(_c : Int32) -> Unit {
  abort("the browser demo host is only available on wasm-gc")
}
