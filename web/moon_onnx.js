// Loader for the moon_onnx wasm-gc module (web/demo). Works in browsers
// with WebAssembly GC (Chrome 119+, Firefox 120+, Safari 18.2+) and Node 22+.
//
//   const rt = await createRuntime(await (await fetch("demo.wasm")).arrayBuffer());
//   const model = rt.load(new Uint8Array(onnxBytes));   // throws on unsupported models
//   const scores = rt.run(model, float32Data, [1, 3, 224, 224]);
//   const vocab = rt.loadVocab(new Uint8Array(vocabTxtBytes));
//   const { embedding, tokens } = rt.embed(textModel, vocab, "a sentence");

export async function createRuntime(wasmBytes) {
  let source = null; // Uint8Array being loaded
  let input = null; // Float32Array being run
  let output = [];
  let chars = [];
  const imports = {
    host: {
      byte: (i) => source[i],
      input: (i) => input[i],
      output: (i, v) => {
        output[i] = v;
      },
      char: (c) => {
        chars.push(c);
      },
    },
  };
  const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
  const ex = instance.exports;

  const takeMessage = () => {
    let s = "";
    for (let i = 0; i < chars.length; i += 4096) {
      s += String.fromCharCode(...chars.slice(i, i + 4096));
    }
    chars = [];
    return s;
  };

  return {
    /** Loads an ONNX model; returns {handle, inputName, dtype, dims, operators}. */
    load(bytes) {
      source = bytes;
      const handle = ex.load_model(bytes.length);
      source = null;
      if (handle < 0) throw new Error(takeMessage());
      ex.describe(handle);
      const [spec, ops] = takeMessage().split("\n");
      const [inputName, dtype, dims] = spec.split("|");
      return {
        handle,
        inputName,
        dtype,
        dims: dims ? dims.split(",") : [],
        operators: ops ? ops.split(" ") : [],
      };
    },
    /** Loads a WordPiece vocab.txt (bytes); returns its handle. */
    loadVocab(bytes) {
      source = bytes;
      const handle = ex.load_vocab(bytes.length);
      source = null;
      if (handle < 0) throw new Error(takeMessage());
      return handle;
    },
    /**
     * Sentence embedding computed in MoonBit (tokenizer, model, mean pooling,
     * L2 normalization); returns {embedding: Float32Array, tokens: string[]}.
     */
    embed(model, vocab, text) {
      source = new TextEncoder().encode(text);
      output = [];
      const n = ex.embed_text(model.handle, vocab, source.length);
      source = null;
      const msg = takeMessage();
      if (n < 0) throw new Error(msg);
      return { embedding: Float32Array.from(output), tokens: msg ? msg.split(" ") : [] };
    },
    /** Runs the model on float32 data of the given 4-D shape; returns a Float32Array. */
    run(model, data, shape) {
      input = data;
      output = [];
      const n = ex.run_model(model.handle, shape[0], shape[1], shape[2], shape[3]);
      input = null;
      if (n < 0) throw new Error(takeMessage());
      return Float32Array.from(output);
    },
  };
}

/** Indices of the k largest scores. */
export function topK(scores, k) {
  return Array.from(scores.keys())
    .sort((a, b) => scores[b] - scores[a] || a - b)
    .slice(0, k);
}

/** Softmax as plain numbers (for display). */
export function softmax(scores) {
  const m = Math.max(...scores);
  const e = Array.from(scores, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
