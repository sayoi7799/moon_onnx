# moon_onnx

[![CI](https://github.com/sayoi7799/moon_onnx/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sayoi7799/moon_onnx/actions/workflows/ci.yml)

**English** | [中文](README.zh.md)

A general-purpose ONNX inference runtime written in pure MoonBit. It reads
standard `.onnx` files and has no external dependencies, and the same code
runs on the **js**, **wasm-gc** and **native** backends.

- Includes its own protobuf decoder, tensors with NumPy broadcasting,
  graph execution, and 49 operators.
- Runs real image-classification models: MNIST, SqueezeNet 1.1,
  MobileNetV2 and ResNet-18. On all three backends the outputs agree with
  onnxruntime within tolerance and the top-5 classes are identical.
- Runs a real text model too: the sentence-embedding model
  **all-MiniLM-L6-v2**, with its own BERT WordPiece tokenizer (package
  `text`) that matches Hugging Face tokenizers token for token. The
  embeddings agree with onnxruntime and cosine-similarity rankings are
  identical on all three backends.
- **[Browser demo](https://sayoi7799.github.io/moon_onnx/)**: digit
  recognition, image classification and **semantic search**. Pure MoonBit
  runs a text model locally in the browser; the data never leaves the device.
- Operator coverage is measured with the official ONNX backend tests
  (onnx v1.22.0). All **323** in-scope node tests pass, and all **125**
  out-of-scope tests (unsupported dtypes, training mode, and so on) are
  correctly rejected with an error that names the node: 121 at load time and
  4 at run time (Dropout, where training mode is an input value). All **69** official pytorch-converted
  tests pass as well.
- Anything unsupported (operator, operator version, attribute, data type)
  is reported **while the model is loading**, naming the node. The runtime
  is built to refuse a model rather than silently compute a wrong result.

## Install

```bash
moon add sayoi7799/moon_onnx
```

Tested with moonc 1.0.0-rc3 (moon 0.1.20261218). CI always installs the latest
MoonBit release; `moon version --all` shows yours.

## Minimal example

A complete program: load a model, print its input, run it once. In a new
project (`moon new myapp && cd myapp && moon add sayoi7799/moon_onnx`), use
this as `cmd/main/moon.pkg`:

```moonbit
import {
  "sayoi7799/moon_onnx/runtime",
  "sayoi7799/moon_onnx/tensor",
  "sayoi7799/moon_onnx/fileio",
}

pkgtype(kind: "executable")
```

and this as `cmd/main/main.mbt`:

```moonbit
fn main {
  try {
    let session = @runtime.Session::from_bytes(@fileio.read_file("mnist-12.onnx"))
    for spec in session.inputs() {
      println("input  " + spec.to_string())
    }
    let image = @tensor.Tensor::zeros(F32, [1, 1, 28, 28])
    let scores = session.run1(image).to_f32_array()
    println("output \{scores.length()} scores")
  } catch {
    e => println("error: \{e}")
  }
}
```

Copy `testdata/models/mnist-12.onnx` from this repository next to
`moon.mod` (it is MIT-licensed; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)),
then run `moon run cmd/main --target native` (or `js`, `wasm-gc`):

```
input  Input3: float32[1,1,28,28]
output 10 scores
```

`scripts/verify_published.sh` runs exactly this against the version published
on mooncakes.io.

## How it differs from existing MoonBit projects

| Project | What it is | How moon_onnx differs |
|---|---|---|
| [HuLunTunTao/moon-ort](https://github.com/HuLunTunTao/moon-ort) | Bindings to the official ONNX Runtime C library; native only | moon_onnx is pure MoonBit with no external runtime library, and runs on js, wasm-gc and native |
| [OJII3/onnxruntime_web](https://github.com/ojii3/onnxruntime-web-mbt) | Bindings to onnxruntime-web; browser only | Same as above; no JavaScript or WASM runtime to ship alongside |
| [QUHONGYE-gif/modelhub](https://github.com/QUHONGYE-gif/moonkit-modelhub) | Contains a pure-MoonBit ONNX executor with 11 operators (Gemm, MatMul, Add, Relu, ...) for small fully-connected models | 49 operators including convolution, pooling, normalization and shape operators. Runs CNNs such as ResNet-18. Handles operator versions from opset 1 to 25, and is measured against the official backend tests |
| soehi/moonlm, majikxu/laya, ... | Inference hand-written for one specific model architecture | Reads any ONNX file whose operators are in the supported set |
| [matrixlt/onnx](https://github.com/matrixlt/moon-onnx) | Also a pure-MoonBit ONNX engine (native, wasm, wasm-gc, js) with V128 SIMD kernels, graph fusions and an AOT compiler that turns a model into MoonBit source. Its GitHub HEAD (7e8c535) covers far more operators (LLM attention, quantization, Resize, LayerNorm, ...) than the 0.2.0 published on mooncakes.io | Measured side by side below |

### moon_onnx vs matrixlt/onnx, measured

Both engines were run on the same machine, with the same tests and inputs, through
[`bench/compare_matrixlt`](bench/compare_matrixlt/run.py). Every engine ran in
its own process, so a crash or hang in one cannot affect another. Two matrixlt
versions were tested: **0.2.0** (what `moon add matrixlt/onnx` installs) and
**HEAD 7e8c535** (2026-11-29, the code its README numbers describe). Full tables:
[`bench/results/summary.md`](bench/results/summary.md). Raw data:
`bench/results/*.csv`.

**Official ONNX backend tests.** This run used *all* tests of onnx v1.22.0,
not just our MVP scope: 1,765 node tests plus 82 pytorch-converted tests. 55 of
them have sequence/optional/string inputs or outputs that the harness cannot
feed, which leaves 1,792. Results are from the native backend. "Correct" uses
the official tolerance (rtol 1e-3, atol 1e-7).

| Engine | correct | **wrong, without an error** | rejected at load | error at run time |
|---|---:|---:|---:|---:|
| moon_onnx 0.2.0 | 427 | **0** | 1,361 | 4 ¹ |
| matrixlt 0.2.0 (Scalar / Simd) | 298 / 297 | **14 / 15** | 1,369 | 111 |
| matrixlt HEAD (Scalar / Simd) | 1,107 / 1,106 | **15 / 15** ² | 632 | 38 ¹ |

¹ Includes the 4 `test_training_dropout*` tests, whose expected output is random.
We reject them with a run-time error; matrixlt returns the input unchanged.
² The Simd backend gets one more test (`test_mish_expanded`) right only at atol 1e-4.

**Four models**, 5 inputs each, compared with onnxruntime. moon_onnx and
matrixlt HEAD (Scalar) match onnxruntime's top-5 on 20/20 on all three backends,
with a maximum error of 1.5e-3, all of it on MNIST logits in the hundreds.
matrixlt 0.2.0 cannot load SqueezeNet 1.1 (`UnsupportedOp(Dropout)`). The Simd
backends work on native and wasm-gc but time out on js (over 120 s for 6 runs).

**Speed**, ResNet-18, ms per image, single thread, release build:

| | native | wasm-gc | js |
|---|---:|---:|---:|
| moon_onnx 0.2.0 | 388 | **547** | **1,213** |
| matrixlt 0.2.0 Scalar / Simd | 1,038 / 140 | 872 / 560 | 3,468 / timeout |
| matrixlt HEAD Scalar / Simd | 417 / **101** | 1,045 / 672 | 2,157 / timeout |

All rows come from the comparison harness, run on the same machine in late
December 2026. The js Simd timeouts are from the first run (2026-12-17) and
were not repeated. The other models are under [Speed](#speed).

**Where matrixlt is ahead**
- **Speed on native.** HEAD with SIMD is about 4× faster than moon_onnx on
  ResNet-18 (101 vs 388 ms). Its scalar code and ours run at about the same
  speed (417 vs 388 ms).
- **MobileNetV2 off native.** HEAD is somewhat faster on js (317 vs 407 ms,
  Scalar) and on wasm-gc (126 vs 133 ms, Simd).
- **Breadth.** HEAD computes 1,107 official tests correctly against our 427. It
  covers 113 operator families that we reject, including attention,
  LayerNormalization, RMSNorm, Resize, ConvTranspose, quantization, LSTM and
  int8 tensors. It also has an AOT compiler, which we do not.

**Where moon_onnx is ahead**
- **No silent wrong results.** Out of 1,792 official tests, moon_onnx never
  returned a wrong result without an error: every test it cannot do correctly
  is rejected and names the node. matrixlt returned wrong values or dtypes with
  no error in 15 tests. These are listed with minimal reproductions in
  [docs/matrixlt-findings.md](docs/matrixlt-findings.md):
  - Resize interpolation modes;
  - ReduceMax/ReduceMin on an empty set;
  - Cast to float16/bfloat16 (the output is float32);
  - MaxPool indices with `storage_order=1`;
  - blocked DequantizeLinear;
  - and, in 0.2.0 only, pooling with `ceil_mode`, AveragePool dilations, and
    Clip with min > max.
- **What you install is what is tested.** The mooncakes.io package is
  the same code CI tests on Linux, macOS and Windows. matrixlt's published
  0.2.0 differs from its GitHub HEAD: it cannot load SqueezeNet, and it has
  111 run-time errors on official tests.
- **wasm-gc and js.** On ResNet-18, moon_onnx is faster than HEAD on
  wasm-gc (547 vs 672 ms for its Simd backend; 0.2.0 Simd is level at 560 ms)
  and on js (1,213 vs 2,157 ms for HEAD Scalar; its Simd backend times out). Our code is the same
  plain loops on every backend, so nothing times out on js.

Next steps for moon_onnx, from the operators matrixlt runs correctly and we
reject:
- common vision and transformer operators: LayerNormalization, Gelu,
  Split, the remaining comparison/logical operators, Resize, ConvTranspose,
  HardSigmoid/HardSwish, PRelu/Elu/Softplus, Instance/GroupNormalization,
  ReduceMin/ReduceL2/ReduceProd, ArgMin, TopK, Tile, Range, CumSum,
  GatherElements/GatherND/ScatterND, DepthToSpace, GlobalMaxPool,
  Floor/Ceil/Round and CastLike;
- int8 tensors;
- later, attention, RMSNormalization and RotaryEmbedding for LLMs.

## API

```moonbit
let session = @runtime.Session::from_bytes(model_bytes)   // raises if unsupported
for spec in session.inputs() {
  println(spec.to_string())                               // e.g. "data: float32[N,3,224,224]"
}
let input = @tensor.Tensor::f32([1, 3, 224, 224], pixels) // or @tensor.from_proto_bytes(pb)
let outputs = session.run([("data", input)])              // [(name, Tensor)] in graph order
```

Sentence embeddings with the `text` package (tokenizer, mean pooling and
normalization in MoonBit; see `cmd/onnx_run` for a complete program):

```moonbit
let wp = @text.WordPiece::from_vocab(vocab_txt)           // BERT uncased vocab.txt
let enc = wp.encode("MoonBit runs ONNX models.")          // [CLS] ... [SEP], at most 256 ids
let n = enc.ids.length()
let ids = @tensor.Tensor::i64([1, n], enc.ids.map(fn(i) { i.to_int64() }))
let mask = @tensor.Tensor::i64([1, n], Array::make(n, 1L))
let types = @tensor.Tensor::i64([1, n], Array::make(n, 0L))
let hidden = session.run([("input_ids", ids), ("attention_mask", mask), ("token_type_ids", types)])[0].1
let emb = @text.l2_normalize(@text.mean_pool(hidden.to_f32_array(), 0, n, 384, Array::make(n, 1)))
let score = @text.cosine_similarity(emb, other_emb)
```

Errors are `@graph.OnnxError`: `DecodeFailed` (malformed protobuf, with the
byte offset), `Unsupported` / `InvalidModel` (at load time, naming the node),
`InvalidInput` (wrong name, dtype, rank or dimension) and `RuntimeFailure`
(naming the node), for example:

```
unsupported: node #0 'det_node' (Det): operator 'Det' is not supported
unsupported: node #0 'bn' (BatchNormalization-15): BatchNormalization with training_mode=1 is not supported
invalid input: input 'Input3' dimension 2 must be 28, got 27 (shape [1,1,27,28])
decode error: protobuf decode error at byte 3 (model.graph): length-delimited field of 9 bytes exceeds remaining 2 bytes
```

### Browser demo

**https://sayoi7799.github.io/moon_onnx/**: handwritten-digit recognition
(MNIST) and image classification (SqueezeNet 1.1, ImageNet labels) on the
first tab, **semantic search** on the second. The runtime is compiled to
wasm-gc and everything is computed in the page; nothing is uploaded, and
onnxruntime-web is not used. It needs a browser with WebAssembly GC
(Chrome 119+, Firefox 120+, Safari 18.2+). SqueezeNet takes about 130 ms per
image there.

**Semantic search: pure MoonBit runs a text model locally in the browser;
the data never leaves the device.** When the tab is first opened, the page
downloads all-MiniLM-L6-v2 (90 MB) and embeds the 40 built-in sentences
(`web/sentences.txt`). Type any English sentence and it shows the five
closest, with their cosine similarity, the WordPiece tokens and the time
(about 60 ms per query in Chrome). Tokenization, the model, mean pooling and
normalization all run in MoonBit; JavaScript only takes the dot products.

`web/demo` exposes five functions (`load_model`, `describe`, `run_model`,
`load_vocab`, `embed_text`) with number-only signatures. Bytes and floats are pulled from JavaScript
through imported callbacks, so no GC objects cross the boundary.
`web/moon_onnx.js` wraps them:

```js
import { createRuntime, topK } from "./moon_onnx.js";
const rt = await createRuntime(await (await fetch("demo.wasm")).arrayBuffer());
const model = rt.load(new Uint8Array(await (await fetch("mnist-12.onnx")).arrayBuffer()));
const scores = rt.run(model, pixels /* Float32Array */, [1, 1, 28, 28]);
const vocab = rt.loadVocab(vocabTxtBytes);                 // Uint8Array
const { embedding, tokens } = rt.embed(textModel, vocab, "Someone is making music.");
```

Build and serve locally (`scripts/fetch_models.py` first):
`bash scripts/build_web.sh && python -m http.server -d _site 8000`.
`node web/smoke_test.mjs` checks the wasm-gc build against onnxruntime's
MNIST output and, for semantic search, all 41 embeddings and the ranking. The Pages workflow runs it before every deploy.

### Command-line example

```bash
moon run cmd/onnx_run --target native --release -- .cache/models/resnet18-v1-7.onnx examples/chelsea.ppm --repeat 5
```

```
model    .cache/models/resnet18-v1-7.onnx (opset 8, 69 nodes, producer '')
operators Add-7 Conv-1 Gemm-7 Relu-6 Flatten-1 MaxPool-8 GlobalAveragePool-1 BatchNormalization-7
input    data: float32[N,3,224,224]
output   resnetv15_dense0_fwd: float32[N,1000]
tensor   float32[1,3,224,224] from examples/chelsea.ppm

top-5:
  #1  class 285  score 15.851796  p=55.9%
  #2  class 281  score 15.005582  p=23.98%
  ...
load     137 ms
infer    389.8 ms average over 5 runs, best 372 ms
```

Text mode for sentence-embedding models:

```bash
moon run cmd/onnx_run --target native --release -- .cache/models/all-MiniLM-L6-v2.onnx "MoonBit runs ONNX models in the browser." --vocab testdata/text/vocab.txt
```

```
tokens   [CLS] moon ##bit runs on ##nx models in the browser . [SEP]
embedding [384] -0.028211134 -0.10295806 0.01648106 -0.07301441 -0.053374883 ...
```

`INPUT` can be a binary PPM or BMP image, which is resized and normalized
according to the model's input shape, or a serialized `TensorProto` (`.pb`),
which is fed to the model unchanged. Options: `--labels FILE` (one class
name per line), `--repeat N`, `--top K`, `--invert` (for MNIST-style models
when the image has a dark digit on light paper), `--vocab FILE` (text mode:
INPUT is a sentence). To convert other image
formats:
`python -c "from PIL import Image; Image.open('a.jpg').convert('RGB').save('a.ppm')"`.

## Supported operators

Versions are listed as `since_version`. The version used by a node is the
largest since_version that is ≤ the model's opset. Versions older than the
ones listed here use legacy semantics and are rejected at load time.

| Group | Operators (oldest supported version) | Types |
|---|---|---|
| Convolution / pooling | Conv (1): groups, depthwise, dilations, `auto_pad`, 1-D/2-D/3-D · MaxPool (1): ceil_mode, dilations, Indices output · AveragePool (1): count_include_pad, ceil_mode · GlobalAveragePool (1) | float32 (MaxPool also uint8) |
| Normalization / activation | BatchNormalization (6, inference only) · Relu (6) · LeakyRelu (6) · Clip (6) · Sigmoid (6) · Tanh (6) · Softmax (1) · LogSoftmax (1) · Dropout (7, inference; training mode only with ratio 0) | float32/float64; Relu and Clip also accept integers |
| Linear algebra | Gemm (6) · MatMul (1) | float32 |
| Element-wise | Add, Sub, Mul, Div (6, NumPy broadcasting, including opset-6 `broadcast`/`axis`) · Pow (7) · Sqrt, Exp, Log, Neg, Abs (6) · Erf (9, float32/float64) · Min, Max (6) | float32, float64, int32, int64, uint8; Sqrt, Exp, Log and Erf floats only; Neg and Pow without uint8 |
| Comparison / selection | Equal (7; floats and uint8 from 11, NaN ≠ NaN) · Where (9) | all 6 MVP types (Equal-7: bool, int32, int64); output of Equal is bool |
| Shape | Reshape (5) · Flatten (1) · Transpose (1) · Concat (4) · Squeeze, Unsqueeze (1) · Slice (1) · Gather (1) · Shape (1) · Cast (6) · Pad (2: constant/reflect/edge/wrap) · Identity (1) · Constant (1) · ConstantOfShape (9) · Expand (8) | all 6 MVP types |
| Reduction | ReduceMean, ReduceSum, ReduceMax (1, axes as attribute or input) · ArgMax (1) | numeric (ReduceMean without uint8; ReduceMax also bool) |

Tensor element types: float32, float64, int32, int64, uint8, bool. Not
supported (all rejected at load time): control flow (If/Loop/Scan), sequences
and maps, quantized operators, string tensors, float16 and other dtypes,
external data files, training mode, and non-default operator domains.

## Official ONNX backend tests

Source: `onnx/backend/test/data/node` at onnx **v1.22.0**, the last release
that commits this data. A test is **in MVP scope** when all of its types and
operators are supported; this label comes from the test's contents (see
`scripts/gen_node_tests.py`), not from our results. An out-of-scope test
counts as **correctly rejected** only when loading or running fails with a
"not supported" error. Function-expanded tests (`*_expanded`) are counted
under the operator they expand. Expected outputs are the official `.pb`
files, compared with the official runner's tolerance (rtol 1e-3, atol 1e-7).
Results are identical on js, wasm-gc and native.

<details><summary>Per-operator results (node tests)</summary>

| operator | official tests | in MVP scope | passed | correctly rejected |
|---|---:|---:|---:|---:|
| Abs | 1 | 1 | 1 | 0 |
| Add | 8 | 3 | 3 | 5 |
| ArgMax | 16 | 16 | 16 | 0 |
| AveragePool | 20 | 20 | 20 | 0 |
| BatchNormalization | 4 | 2 | 2 | 2 |
| Cast | 60 | 2 | 2 | 58 |
| Clip | 24 | 10 | 10 | 14 |
| Concat | 12 | 12 | 12 | 0 |
| Constant | 1 | 1 | 1 | 0 |
| ConstantOfShape | 3 | 3 | 3 | 0 |
| Conv | 6 | 6 | 6 | 0 |
| Div | 10 | 5 | 5 | 5 |
| Dropout | 12 | 8 | 8 | 4 |
| Equal | 10 | 3 | 3 | 7 |
| Erf | 1 | 1 | 1 | 0 |
| Exp | 2 | 2 | 2 | 0 |
| Expand | 2 | 2 | 2 | 0 |
| Flatten | 9 | 9 | 9 | 0 |
| Gather | 4 | 4 | 4 | 0 |
| Gemm | 11 | 11 | 11 | 0 |
| GlobalAveragePool | 2 | 2 | 2 | 0 |
| Identity | 3 | 1 | 1 | 2 |
| LeakyRelu | 6 | 3 | 3 | 3 |
| Log | 2 | 2 | 2 | 0 |
| LogSoftmax | 21 | 21 | 21 | 0 |
| MatMul | 7 | 7 | 7 | 0 |
| Max | 14 | 8 | 8 | 6 |
| MaxPool | 19 | 19 | 19 | 0 |
| Min | 14 | 8 | 8 | 6 |
| Mul | 9 | 4 | 4 | 5 |
| Neg | 2 | 2 | 2 | 0 |
| Pad | 6 | 6 | 6 | 0 |
| Pow | 12 | 10 | 10 | 2 |
| ReduceMax | 10 | 10 | 10 | 0 |
| ReduceMean | 8 | 8 | 8 | 0 |
| ReduceSum | 12 | 12 | 12 | 0 |
| Relu | 2 | 1 | 1 | 1 |
| Reshape | 10 | 10 | 10 | 0 |
| Shape | 11 | 11 | 11 | 0 |
| Sigmoid | 2 | 2 | 2 | 0 |
| Slice | 8 | 8 | 8 | 0 |
| Softmax | 21 | 21 | 21 | 0 |
| Sqrt | 2 | 2 | 2 | 0 |
| Squeeze | 2 | 2 | 2 | 0 |
| Sub | 9 | 4 | 4 | 5 |
| Tanh | 2 | 2 | 2 | 0 |
| Transpose | 7 | 7 | 7 | 0 |
| Unsqueeze | 7 | 7 | 7 | 0 |
| Where | 2 | 2 | 2 | 0 |
| **total** | **448** | **323** | **323** | **125** |

</details>

pytorch-converted tests (`onnx/backend/test/data/pytorch-converted`): the 69
tests that use only MVP operators. They cover Conv1d/2d/3d, grouped,
depthwise, dilated and strided convolutions, as well as pooling, padding and
BatchNorm.

<details><summary>Results (pytorch-converted)</summary>

| defining operator | official tests | in MVP scope | passed | correctly rejected |
|---|---:|---:|---:|---:|
| Abs | 1 | 1 | 1 | 0 |
| AveragePool | 7 | 7 | 7 | 0 |
| BatchNormalization | 5 | 5 | 5 | 0 |
| Conv | 26 | 26 | 26 | 0 |
| Exp | 1 | 1 | 1 | 0 |
| Gather | 2 | 2 | 2 | 0 |
| Gemm | 1 | 1 | 1 | 0 |
| LeakyRelu | 2 | 2 | 2 | 0 |
| LogSoftmax | 3 | 3 | 3 | 0 |
| MaxPool | 8 | 8 | 8 | 0 |
| Neg | 1 | 1 | 1 | 0 |
| Pad | 4 | 4 | 4 | 0 |
| Relu | 1 | 1 | 1 | 0 |
| Sigmoid | 1 | 1 | 1 | 0 |
| Softmax | 3 | 3 | 3 | 0 |
| Tanh | 1 | 1 | 1 | 0 |
| Transpose | 2 | 2 | 2 | 0 |
| **total** | **69** | **69** | **69** | **0** |

</details>

## Models

| Model | File (ONNX Model Zoo) | opset | Producer | License |
|---|---|---|---|---|
| MNIST | mnist-12.onnx | 12 | CNTK 2.5.1 | MIT |
| SqueezeNet 1.1 | squeezenet1.1-7.onnx | 7 | MXNet | Apache-2.0 |
| MobileNetV2 | mobilenetv2-12.onnx | 12 | PyTorch 1.8 | Apache-2.0 |
| ResNet-18 v1 | resnet18-v1-7.onnx | 8 | MXNet | Apache-2.0 |
| all-MiniLM-L6-v2 (sentence embeddings) | onnx/model.onnx from Hugging Face `sentence-transformers/all-MiniLM-L6-v2` | 14 | PyTorch 2.5 | Apache-2.0 (base model MIT) |

Agreement with onnxruntime 1.31.1 (CPU, 1 thread, graph optimizations
disabled), with 5 inputs per model. The tolerance is
|ours − ort| ≤ 1e-4 + 1e-3·|ort|, and the top-5 classes must match exactly,
in the same order. All four models give identical results on js, wasm-gc and
native:

| Model | Inputs | Top-1 same | Top-5 same (incl. order) | Max abs error | Max rel error |
|---|---:|---:|---:|---:|---:|
| mnist-12 | 5 | 5/5 | 5/5 | 1.5e-3 (logits are on the order of 10³) | 2.5e-6 |
| squeezenet1.1-7 | 5 | 5/5 | 5/5 | 2.3e-5 | 7.7e-6 |
| mobilenetv2-12 | 5 | 5/5 | 5/5 | 1.5e-5 | 5.2e-4 |
| resnet18-v1-7 | 5 | 5/5 | 5/5 | 1.5e-5 | 1.9e-3 |

For comparison, onnxruntime's own optimized and unoptimized outputs for these
inputs differ by up to 1.5e-3 (MNIST) and 1.3e-5 (ImageNet models).

**all-MiniLM-L6-v2**: 40 corpus sentences (`web/sentences.txt`) and 10 queries,
same tolerance, on js, wasm-gc and native:

| Check | Result |
|---|---|
| token ids from the `text` tokenizer vs Hugging Face tokenizers | 50/50 identical |
| `last_hidden_state` (4 sentences) | max abs error 2.8e-6 |
| sentence embeddings (mean pooling + L2 normalization) | max abs error 1.9e-7 |
| padded batch of 6 sentences vs one at a time | same embeddings |
| corpus ranked by cosine similarity, for every query | 10/10 orders identical (all 40 positions) |

The tokenizer alone is compared with Hugging Face tokenizers 0.23.3 on 439
inputs (sentences in many scripts, accents, CJK, Hangul, emoji, control and
zero-width characters, long words, truncation, 400 random strings): every
normalized string, word split, token and id is identical.

**Why this tolerance:** a float32 accumulation over about 20 layers picks up
about 1e-5 relative error from summation order alone (onnxruntime's MLAS
kernels use FMA and a different blocking). 1e-3 relative / 1e-4 absolute is
two orders of magnitude above that, yet far below any change that could
reorder classes. The top-5 check enforces that directly.

## Speed

Single thread, release builds, one 224×224 image (MNIST: one 28×28 image),
on a Windows 11 laptop. moon_onnx and matrixlt were timed by the same program
(`bench/compare_matrixlt`, average of 5 runs after a warm-up; moon_onnx's MNIST
is the average of 100 runs of `onnx_run`, since the timer resolution is 1 ms).
Repeated runs vary by up to about 15% on native and wasm-gc and 20% on js.

| Model | Backend | moon_onnx 0.1.1 | moon_onnx 0.2.0 | matrixlt/onnx HEAD Scalar / Simd ¹ | onnxruntime 1.31.1 ² |
|---|---|---:|---:|---:|---:|
| mnist-12 | native | 0.67 ms | **0.32 ms** | 0.2 / 0.2 ms | < 0.1 ms |
| | wasm-gc | 0.60 ms | **0.35 ms** | 3.8 / 3.2 ms | |
| | js (Node 24) | 1.72 ms | **0.99 ms** | 5.2 / 100 ms | |
| squeezenet1.1-7 | native | 221 ms | **102 ms** | 89 / 27 ms | 4.7 ms |
| | wasm-gc | 204 ms | **125 ms** | 216 / 137 ms | |
| | js (Node 24) | 660 ms | **328 ms** | 345 ms / timeout | |
| mobilenetv2-12 | native | 198 ms | **87 ms** | 85 / 27 ms | 5.1 ms |
| | wasm-gc | 190 ms | **133 ms** | 211 / 126 ms | |
| | js (Node 24) | 753 ms | **407 ms** | 317 ms / timeout | |
| resnet18-v1-7 | native | 1,020 ms | **388 ms** | 417 / 101 ms | 23.2 ms |
| | wasm-gc | 901 ms | **547 ms** | 1,045 / 672 ms | |
| | js (Node 24) | 3,366 ms | **1,213 ms** | 2,157 ms / timeout | |
| all-MiniLM-L6-v2 ³ | native | — | **44 ms** | not measured | 2.4 ms |
| | wasm-gc | — | **49 ms** | | |
| | js (Node 24) | — | **116 ms** | | |

¹ Same round as the 0.2.0 column, except the js Simd figures (2026-12-17,
where the image models take over 120 s for 6 runs). The 0.1.1 column is also
from 2026-12-17.
² CPU, 1 thread, all graph optimizations (`python scripts/bench_ort.py`).
³ One 12-token sentence including tokenization and pooling (`onnx_run --vocab`,
average of 20 runs). 0.1.1 could not load it (Erf, Equal and Where were missing).

All backends predict the same class for the example image (285, chelsea).

**What changed in this version.** A profile came first: on ResNet-18 the
matrix multiplication inside Conv took about 87% of the time, im2col and its
allocation about 2.5%, BatchNormalization 0.2%.
- GEMM checks its bounds once per call, then runs unchecked loops that update
  four rows of the output per row of B. On native the C compiler vectorizes
  the inner loop; on wasm-gc and js the per-element checks are gone. Every
  output still adds its products in the same order, so results are
  bit-for-bit unchanged.
- Depthwise convolution, 2-D MaxPool/AveragePool and im2col handle the
  interior of the image without bounds tests, im2col reuses one buffer, and
  Relu/Clip run a plain loop. Also bit-for-bit unchanged.
- Conv + BatchNormalization pairs are folded into the Conv weights at load
  time. This changes the last bits of ResNet-18's output (max error against
  onnxruntime 1.1e-5 → 1.5e-5, same top-5) and its speedup is within noise.
- No SIMD. MoonBit's `moonbitlang/core/simd` is experimental and loads vectors
  from byte arrays only. In a test GEMM it was 8× slower than plain loops on
  wasm-gc and thousands of times slower on js, where it is emulated; on native
  the C compiler already vectorizes the plain loop to the same speed. That is
  the same pattern as matrixlt's Simd backend: fast on native, timeouts on js.

The remaining gap to onnxruntime (17× on ResNet-18, native) comes mostly from
its hand-written SIMD kernels with FMA, packed weights and register tiling.

## Architecture

| Package | Role |
|---|---|
| `proto` | Protobuf wire-format decoder and ONNX messages (Model/Graph/Node/Attribute/Tensor/ValueInfo) |
| `tensor` | Tensor type (one contiguous buffer per dtype), shapes, strides, broadcasting, TensorProto → Tensor |
| `ops` | Operator kernels and the registry: version resolution, attribute and type validation at load time |
| `graph` | Model loading, topological sort, Constant folding, Conv + BatchNormalization folding, liveness-based release, execution |
| `runtime` | Public `Session` API |
| `vision` | Image decoding (PPM/BMP), resize/crop, ImageNet normalization, top-k (used by the examples) |
| `text` | BERT WordPiece tokenizer (normalization, pre-tokenization, WordPiece, [CLS]/[SEP]) with character tables generated from Hugging Face tokenizers; mean pooling, L2 normalization, cosine similarity |
| `fileio` | File reading for tests and the CLI (native/wasm-gc: moonbitlang/x/fs; js: Node fs) |
| `cmd/onnx_run` | Command-line classifier |
| `web/demo` | wasm-gc build with a number-only JS interface (browser demo) |
| `tests/node`, `tests/models`, `tests/edge`, `tests/text`, `tests/fuzz` | Official backend tests, whole-model tests (image and text), edge cases, tokenizer vs Hugging Face tokenizers, regression graphs from the differential tests |
| `fuzz/runner`, `fuzz/check` | Runner and output comparison for the differential tests (not in the published package) |

## Tests

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on Linux,
macOS and Windows, for each of the js, wasm-gc and native backends:
`moon check --deny-warn`, `moon build` and `moon test`, with all five models
downloaded (a skipped model test fails the job). A lint job checks
`moon fmt --check`, that `moon info` leaves the committed `.mbti` files
unchanged, the third-party notices, and that the operator tables, test totals
and version in the documents match the code (`scripts/check_docs.py`). A third job regenerates all test data
(see below), and a fourth runs the differential tests (next section) on 200
random graphs per backend. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

`moon test --target js|wasm-gc|native` runs:

1. **protobuf / tensor**: decoder output compared with the `onnx` Python
   package for mnist-12, official test files, a hand-built model covering
   every attribute and storage form, truncated prefixes and malformed
   messages; TensorProto conversion compared with `onnx.numpy_helper`;
   broadcasting compared with NumPy.
2. **operators**: all official backend node tests and pytorch-converted
   tests, as above.
3. **models**: the four image models and all-MiniLM-L6-v2 against onnxruntime. mnist-12 is committed;
   the others are skipped with a message until `scripts/fetch_models.py`
   has downloaded them. CI downloads them and fails if any test is skipped.
4. **cross-backend**: each backend is checked against the same
   onnxruntime/ONNX reference values.
5. **tokenizer**: the `text` package against Hugging Face tokenizers on 439
   inputs, stage by stage.
6. **edge cases**: truncated and corrupted model files (every prefix up to
   2 KB), unsupported operators, domains, attributes, dtypes and opsets,
   cycles and undefined values, input dtype/rank/dimension/symbolic-dimension
   mismatches, runtime errors that name the node, and empty tensors.
7. **fuzz regressions**: every random graph that once exposed a bug
   (next section), with onnxruntime's outputs.

Test data is embedded as `.mbt` files where practical, so it runs on every
backend. The larger models are read from disk at test time; `fileio` makes
this work on wasm-gc as well, through moonrun.

## Differential testing

The official tests check each operator on a few hand-picked cases.
[`scripts/fuzz_ops.py`](scripts/fuzz_ops.py) checks combinations nobody
picked: it builds small random ONNX graphs (1-3 inputs, 1-6 nodes drawn
from 48 supported operators, random dtypes, shapes, attributes, broadcasting
and opsets 11-21), runs each through moon_onnx
([`fuzz/runner`](fuzz/runner/main.mbt)) and onnxruntime 1.31.1, and
compares every output. Graph *i* depends only on (seed, *i*), so any graph
can be replayed. CI runs the same 200 graphs on every push, on each backend;
large batches run locally:

```bash
python scripts/fuzz_ops.py --count 200 --backend js        # what CI runs (also native, wasm-gc)
python scripts/fuzz_ops.py --count 10000 --seed 1          # a large batch, ~4 min on native
python scripts/fuzz_ops.py --seed 1 --case 1234 --keep     # replay one graph
```

**Valid graphs only.** A graph grows one node at a time, and a candidate
node is kept only if the partial graph passes `onnx.checker` (full check),
strict shape inference, and an onnxruntime run; otherwise it is dropped and
another drawn. Because every intermediate value is then known, later nodes
also avoid inputs whose result the spec leaves undefined: integer division
by zero, Cast of NaN/inf/out-of-range values to integers, out-of-range
indices, NaN in ArgMax/ReduceMax/MaxPool, ReduceMean over an empty set, and
computed values within rounding error of 0 in Log, Sqrt, Pow and Div.
Operators whose output jumps on a last-bit difference (Equal, ArgMax, Cast
to integer, Where's condition) only get exactly computed inputs.

**When onnxruntime fails or disagrees.** A node that onnxruntime cannot
run is dropped while building and counted, never compared. Floats are
compared within 1e-4 + 1e-3·|expected|; integers, booleans, shapes and the
positions of NaN and infinities exactly. On a mismatch ONNX's reference
implementation (`onnx.reference`) is asked: if onnxruntime differs from it
and moon_onnx agrees with it, the graph is listed as an onnxruntime
deviation, not a failure. A graph that makes the MoonBit process die is
rerun alone, so the crashing graph is named.

**Results.** Two batches of 10,000 graphs (seeds 1 and 2, native, 69,990
nodes): 19,991 compared, 19,960 equal, 0 moon_onnx failures, and 31 where
onnxruntime itself differs (below); for the other 9 no valid graph was
found. While building, 346 candidate nodes were dropped as invalid and 1,065
because onnxruntime could not run them. The CI batch passes on native,
wasm-gc and js (199 compared, all equal; 1 not generated).

**Bugs found.** Six, all fixed; each graph is now a regression test in
[`tests/fuzz`](tests/fuzz) (list: [`scripts/fuzz_regressions.txt`](scripts/fuzz_regressions.txt);
details in [docs/bugs-found.md](docs/bugs-found.md)). The graph numbers are
those of the generator at the time of the find; later generator changes
renumber the random graphs, so the saved model files, not the numbers, are
the regression tests.

| Bug | Found by | Fix |
|---|---|---|
| MaxPool/AveragePool raised an error when the kernel is wider than the padded input (the spec gives 0 outputs, or 1 in ceil mode) | default seed, graphs 27, 78 | db31ea4 |
| BatchNormalization rejected float64, although this README listed it | default seed, graph 42 | 4f2e618 |
| Integer Clip with min > max returned min (float Clip and onnxruntime: max) | default seed, graph 207 | 4531dd8 |
| Clip without bounds let ±inf through (the spec's defaults are lowest()/max()) | seed 2, graph 3326 | 6064a5d |
| Slice with a negative step on a size-0 axis gave length 1: wrong shape, or an out-of-bounds read that crashed the native backend | seed 1, graphs 3047, 2373 | fd99135 |
| MaxPool window lying only in padding gave -inf; the spec says nothing, onnxruntime gives lowest(), now so does moon_onnx | seed 1, graph 5972 | 615fe26 |

With these six fixes reverted, the same generator fails on 142 of the 9,995 graphs of
seed 1, two of them crashes.

**onnxruntime deviations found** (31 graphs of the 20,000; not
counted as failures):

| Deviation | Graphs |
|---|---:|
| MaxPool/AveragePool with a kernel wider than the padded input and stride > 1: onnxruntime rounds the negative quotient towards 0 and gives 1 output; the spec's floor, `onnx.reference` and moon_onnx give 0 | 25, plus 1 that then only runs in onnxruntime |
| LogSoftmax with a NaN on the axis: onnxruntime returns finite values next to it; `onnx.reference` and moon_onnx return NaN for the whole axis | 3 |
| Gemm with an inner dimension of 0: onnxruntime returns C without multiplying by `beta` | 1 |
| AveragePool window holding only padding (0/0, undefined in the spec): onnxruntime gives 0, `onnx.reference` and moon_onnx NaN | 1 |

**Does it catch bugs?** [`scripts/fuzz_mutants.py`](scripts/fuzz_mutants.py)
injects one known bug at a time into the MoonBit sources, runs the CI batch
(200 graphs, native) and, for comparison, the rest of `moon test`:

| Injected bug | Random graphs that catch it | `moon test` catches it |
|---|---:|:---:|
| GEMM: wrong sign in the rows left over when m is not a multiple of 4 | 29 / 199 | yes |
| Broadcasting: size-1 dimensions are not broadcast | 36 / 199 | yes |
| Slice: with a negative step, index 0 is never reached | 7 / 199 | **no** |
| AveragePool: count_include_pad ignores the begin padding | **0 / 199** | yes |
| Where: float32 branches swapped | 12 / 199 | yes |
| Gather: negative indices off by one | 12 / 199 | yes |

The two complement each other: the Slice bug passes every other test, and
the AveragePool bug needs a combination so rare that only 6 of 4,996 random
graphs hit it, while an official test covers it.

## Regenerating the test data

All expected values come from the official ONNX test data and from
onnxruntime; none are written by hand. Versions are pinned in
`scripts/requirements.txt` (onnx 1.22.0, onnxruntime 1.31.1, numpy 2.3.5,
tokenizers 0.23.3, Python 3.12).

Everything at once, followed by a comparison with the committed files:

```bash
PYTHON=.cache/venv/Scripts/python bash scripts/regenerate_all.sh
```

The CI job "regenerate test data" runs this on every push. Regenerated files
must be byte-identical to the repository, with one exception: onnxruntime's
float32 outputs (`testdata/expected/*.pb`) may differ in the last bits between
CPUs, because onnxruntime picks kernels by instruction set. Those must agree
within 1e-5 relative and keep the same top-5 (`scripts/compare_regenerated.py`).

Step by step:

```bash
py -3.12 -m venv .cache/venv
.cache/venv/Scripts/python -m pip install -r scripts/requirements.txt
.cache/venv/Scripts/python scripts/fetch_test_data.py    # onnx v1.22.0 backend tests (git SHA-1 verified)
.cache/venv/Scripts/python scripts/fetch_models.py       # Model Zoo models + sample data, all-MiniLM-L6-v2 (sha256 verified)
.cache/venv/Scripts/python scripts/gen_proto_fixtures.py # proto/fixtures_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_tensor_fixtures.py
.cache/venv/Scripts/python scripts/gen_op_schemas.py     # ops/schemas.mbt from onnx.defs
.cache/venv/Scripts/python scripts/gen_node_tests.py     # tests/node/data_*_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_model_tests.py    # testdata/expected, tests/models/manifest_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_text_model_tests.py # testdata/expected/all-MiniLM-L6-v2, tests/models/text_manifest_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_edge_fixtures.py
.cache/venv/Scripts/python scripts/gen_text_tables.py     # text/unicode_tables.mbt from tokenizers
.cache/venv/Scripts/python scripts/gen_tokenizer_fixtures.py # tests/text/fixtures_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_samples.py        # web/samples/*.jpg, examples/*
moon fmt                                                 # generated .mbt files are committed formatted
bash scripts/bench.sh 5 && .cache/venv/Scripts/python scripts/bench_ort.py
```

On Linux/macOS, use `.cache/venv/bin/python` instead.

## Sources and licenses

moon_onnx is licensed under Apache-2.0 (see `LICENSE`). It is an independent
implementation in MoonBit. Only the specifications and observable behavior
were consulted:

- [ONNX specification and operator documentation](https://onnx.ai/onnx/operators/)
  and `onnx.proto` (Apache-2.0) define the semantics. `ops/schemas.mbt` is
  generated from the `onnx.defs` operator schemas (names, versions,
  attribute lists).
- onnxruntime (MIT) behavior is used as the reference for model outputs.
  None of its code is used.

The repository, the mooncakes.io package and the browser demo site also
distribute third-party models and data. Their licenses are **not** replaced by
this project's Apache-2.0 license. **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**
lists, for every item, where each copy is, its upstream (pinned commit, sha256)
and the upstream license statement. Full license texts are in [`LICENSES/`](LICENSES/).
Summary:

| Material | Where it is distributed | License |
|---|---|---|
| `mnist-12.onnx` (ONNX Model Zoo) | repo `testdata/models/`; embedded in `proto/fixtures_wbtest.mbt` and `tensor/fixtures_wbtest.mbt` (also in the package); website | MIT, Copyright (c) Microsoft Corporation (CNTK): `LICENSES/MIT-CNTK.txt` |
| ONNX backend test data (onnx v1.22.0) | repo `tests/node/`; parts in the proto/tensor fixtures (also in the package) | Apache-2.0 |
| `squeezenet1.1-7.onnx` (ONNX Model Zoo) | website only | Apache-2.0 |
| `mobilenetv2-12.onnx`, `resnet18-v1-7.onnx` (ONNX Model Zoo) | not distributed (downloaded for tests) | Apache-2.0 |
| `web/synset.txt` (ONNX Model Zoo) | repo, website | Apache-2.0 |
| scikit-image sample photos (resized) | repo `web/samples/`, `testdata/images/`, `examples/`; website | public domain / CC0 (scikit-image `LICENSE.txt` also included) |
| BERT uncased `vocab.txt` (all-MiniLM-L6-v2 / bert-base-uncased) | repo `testdata/text/`; tokens in `tests/text/fixtures_wbtest.mbt`; website | Apache-2.0 |
| tokenizer character tables `text/unicode_tables.mbt` (generated from Hugging Face tokenizers, Unicode data) | repo, package | Unicode License v3: `LICENSES/Unicode-License-v3.txt` |
| `all-MiniLM-L6-v2.onnx` (sentence-transformers) | website only | Apache-2.0; base model MIT, Copyright (c) Microsoft Corporation: `LICENSES/MIT-Microsoft-unilm.txt` |

The copies carry their notices: `testdata/models/NOTICE.md`, the header
comment of each generated fixture file, `THIRD_PARTY_NOTICES.md` and
`LICENSES/` in the mooncakes.io package, and a footer link on the website.
CI checks that every third-party data file in the repository has an entry in
THIRD_PARTY_NOTICES.md (`scripts/check_third_party_notices.py`).
