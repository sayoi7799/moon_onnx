// Exported entry points. All values cross the boundary as numbers:
// bytes and floats are pulled from the host one by one, results and
// messages are pushed back through host callbacks.

///|
let sessions : Array[@runtime.Session] = []

///|
fn emit(msg : String) -> Unit {
  for i in 0..<msg.length() {
    host_char(msg.code_unit_at(i).to_int())
  }
}

///|
/// Loads a model of `len` bytes; returns its handle (>= 0) or -1 after
/// emitting the error message.
#export_name("load_model")
pub fn load_model(len : Int32) -> Int32 {
  let bytes = Bytes::makei(len, fn(i) { host_byte(i).to_byte() })
  try {
    sessions.push(@runtime.Session::from_bytes(bytes))
    sessions.length() - 1
  } catch {
    e => {
      emit(Show::to_string(e))
      -1
    }
  }
}

///|
/// Emits "name|dtype|d0,d1,..." for the model's single input, then
/// "\n" and the operator list.
#export_name("describe")
pub fn describe(handle : Int32) -> Unit {
  let s = sessions[handle]
  let spec = s.inputs()[0]
  let dims = match spec.shape() {
    Some(ds) => ds.map(fn(d) { Show::to_string(d) }).join(",")
    None => ""
  }
  emit("\{spec.name()}|\{spec.dtype()}|\{dims}\n\{s.operators().join(" ")}")
}

///|
/// Runs the model on a float32 input of shape [d0, d1, d2, d3] read from
/// the host. Returns the number of output elements (pushed with
/// host_output), or -1 after emitting the error message.
#export_name("run_model")
pub fn run_model(
  handle : Int32,
  d0 : Int32,
  d1 : Int32,
  d2 : Int32,
  d3 : Int32,
) -> Int32 {
  try {
    let n = d0 * d1 * d2 * d3
    let data = FixedArray::makei(n, fn(i) { Float::from_double(host_input(i)) })
    let input = @tensor.Tensor::new([d0, d1, d2, d3], F32(data))
    let out = sessions[handle].run1(input).to_f32_array()
    for i in 0..<out.length() {
      host_output(i, out[i].to_double())
    }
    out.length()
  } catch {
    e => {
      emit(Show::to_string(e))
      -1
    }
  }
}

///|
let vocabs : Array[@text.WordPiece] = []

///|
/// Reads `len` UTF-8 bytes from the host as a string.
fn host_string(len : Int32) -> String {
  @utf8.decode(Bytes::makei(len, fn(i) { host_byte(i).to_byte() })[:]) catch {
    _ => ""
  }
}

///|
/// Loads a WordPiece vocab.txt of `len` UTF-8 bytes; returns its handle
/// (>= 0) or -1 after emitting the error message.
#export_name("load_vocab")
pub fn load_vocab(len : Int32) -> Int32 {
  try {
    vocabs.push(@text.WordPiece::from_vocab(host_string(len)))
    vocabs.length() - 1
  } catch {
    e => {
      emit(Show::to_string(e))
      -1
    }
  }
}

///|
/// Sentence embedding of a text of `len` UTF-8 bytes, computed entirely
/// here: WordPiece tokenization, the encoder model (inputs input_ids,
/// attention_mask and optionally token_type_ids), mean pooling and L2
/// normalization. Emits the tokens separated by spaces, pushes the
/// embedding with host_output and returns its length, or -1 after emitting
/// the error message.
#export_name("embed_text")
pub fn embed_text(model : Int32, vocab : Int32, len : Int32) -> Int32 {
  try {
    let session = sessions[model]
    let enc = vocabs[vocab].encode(host_string(len))
    let n = enc.ids.length()
    let feeds = []
    for spec in session.inputs() {
      let values : Array[Int64] = match spec.name() {
        "input_ids" => enc.ids.map(fn(i) { i.to_int64() })
        "attention_mask" => Array::make(n, 1L)
        "token_type_ids" => Array::make(n, 0L)
        other => fail("unexpected model input '\{other}'")
      }
      feeds.push((spec.name(), @tensor.Tensor::i64([1, n], values)))
    }
    let hidden = session.run(feeds)[0].1
    let dim = hidden.shape()[2]
    let emb = @text.l2_normalize(
      @text.mean_pool(hidden.to_f32_array(), 0, n, dim, Array::make(n, 1)),
    )
    emit(enc.tokens.join(" "))
    for i in 0..<dim {
      host_output(i, emb[i].to_double())
    }
    dim
  } catch {
    e => {
      emit(Show::to_string(e))
      -1
    }
  }
}
