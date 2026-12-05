// Functions provided by the JavaScript host (module "host").

///|
/// Byte i of the buffer the host is currently passing in.
fn host_byte(i : Int32) -> Int32 = "host" "byte"

///|
/// Element i of the float32 input the host is currently passing in.
fn host_input(i : Int32) -> Double = "host" "input"

///|
/// Receives output element i.
fn host_output(i : Int32, v : Double) -> Unit = "host" "output"

///|
/// Receives one UTF-16 code unit of a message (error text, model description).
fn host_char(c : Int32) -> Unit = "host" "char"
