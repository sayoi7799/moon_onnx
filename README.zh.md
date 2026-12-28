# moon_onnx

[![CI](https://github.com/sayoi7799/moon_onnx/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sayoi7799/moon_onnx/actions/workflows/ci.yml)

[English](README.md) | **中文**

用纯 MoonBit 写的通用 ONNX 推理运行时。它读取标准的 `.onnx` 文件，不依赖任何外部库，同一份代码在 **js**、**wasm-gc**、**native** 三个后端上运行。

- 自带 protobuf 解码器、支持 NumPy 广播的张量、图执行和 49 个算子。
- 能运行真实的图像分类模型：MNIST、SqueezeNet 1.1、MobileNetV2、ResNet-18。三个后端上的输出都与 onnxruntime 在误差范围内一致，前 5 个类别完全相同。
- 也能运行真实的文本模型：句子向量模型 **all-MiniLM-L6-v2**，配有自己实现的 BERT WordPiece 分词器（`text` 包），和 Hugging Face tokenizers 逐个 token 一致。三个后端上的句向量都与 onnxruntime 一致，余弦相似度的排序完全相同。
- **[浏览器演示](https://sayoi7799.github.io/moon_onnx/)**：手写数字识别、图片分类和**语义搜索**。纯 MoonBit 在浏览器里本地运行文本模型，数据不出设备。
- 算子覆盖用 ONNX 官方 backend 测试（onnx v1.22.0）衡量：范围内的 **323** 个 node 测试全部通过，范围外的 **125** 个（不支持的数据类型、训练模式等）全部被正确拒绝，报错会指出节点：121 个在加载时，4 个在运行时（Dropout 的训练模式是由输入值决定的）。**69** 个官方 pytorch-converted 测试也全部通过。
- 任何不支持的内容（算子、算子版本、属性、数据类型）都在**加载模型时**报错，并指出是哪个节点。设计原则是宁可拒绝，也不悄悄算出错误的结果。

## 安装

```bash
moon add sayoi7799/moon_onnx
```

用 moonc 1.0.0-rc3（moon 0.1.20261218）测试通过。CI 每次都安装最新版 MoonBit；`moon version --all` 可以查看你本机的版本。

## 最小示例

一个完整的程序：加载模型，打印输入，运行一次。在新项目里（`moon new myapp && cd myapp && moon add sayoi7799/moon_onnx`），把下面的内容作为 `cmd/main/moon.pkg`：

```moonbit
import {
  "sayoi7799/moon_onnx/runtime",
  "sayoi7799/moon_onnx/tensor",
  "sayoi7799/moon_onnx/fileio",
}

pkgtype(kind: "executable")
```

把下面的内容作为 `cmd/main/main.mbt`：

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

从本仓库复制 `testdata/models/mnist-12.onnx` 到 `moon.mod` 所在目录（它以 MIT 许可，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)），然后运行 `moon run cmd/main --target native`（或 `js`、`wasm-gc`）：

```
input  Input3: float32[1,1,28,28]
output 10 scores
```

`scripts/verify_published.sh` 会对 mooncakes.io 上已发布的版本原样运行这个示例。

## 和现有 MoonBit 项目的区别

| 项目 | 是什么 | moon_onnx 的不同 |
|---|---|---|
| [HuLunTunTao/moon-ort](https://github.com/HuLunTunTao/moon-ort) | 官方 ONNX Runtime C 库的绑定，只能用在 native | moon_onnx 是纯 MoonBit，不需要外部运行库，能跑在 js、wasm-gc、native 上 |
| [OJII3/onnxruntime_web](https://github.com/ojii3/onnxruntime-web-mbt) | onnxruntime-web 的绑定，只能用在浏览器 | 同上；不用另外带一个 JavaScript 或 WASM 运行时 |
| [QUHONGYE-gif/modelhub](https://github.com/QUHONGYE-gif/moonkit-modelhub) | 内含一个纯 MoonBit 的 ONNX 执行器，有 11 个算子（Gemm、MatMul、Add、Relu 等），只能跑小型全连接模型 | 49 个算子，包括卷积、池化、归一化和形状算子；能跑 ResNet-18 这样的卷积网络；按版本处理 opset 1 到 25 的算子语义，并用官方 backend 测试衡量 |
| soehi/moonlm、majikxu/laya 等 | 针对某一种模型结构手写的推理 | 能读取任何只用到支持范围内算子的 ONNX 文件 |
| [matrixlt/onnx](https://github.com/matrixlt/moon-onnx) | 同样是纯 MoonBit 的 ONNX 引擎（native、wasm、wasm-gc、js），有 V128 SIMD 内核、图融合，以及把模型编译成 MoonBit 源码的 AOT 编译器。它 GitHub 上的 HEAD（7e8c535）支持的算子（LLM 注意力、量化、Resize、LayerNorm 等）远多于 mooncakes.io 上发布的 0.2.0 | 见下文的实测对比 |

### moon_onnx 与 matrixlt/onnx 的实测对比

两个引擎在同一台机器上、用同样的测试和输入运行，对比程序见 [`bench/compare_matrixlt`](bench/compare_matrixlt/run.py)。每个引擎都在单独的进程里运行，一个崩溃或卡住不会影响其他引擎。matrixlt 测了两个版本：**0.2.0**（`moon add matrixlt/onnx` 装到的版本）和 **HEAD 7e8c535**（2026-11-29，即它 README 里那些数字对应的代码）。完整表格见 [`bench/results/summary.md`](bench/results/summary.md)，原始数据在 `bench/results/*.csv`。

**ONNX 官方 backend 测试。** 这次用的是 onnx v1.22.0 的*全部*测试，不限于我们的 MVP 范围：1,765 个 node 测试加 82 个 pytorch-converted 测试。其中 55 个的输入或输出是序列、可选值或字符串，对比程序没法喂数据，剩下 1,792 个。以下结果都在 native 后端上得出，「算对」采用官方误差标准（rtol 1e-3，atol 1e-7）。

| 引擎 | 算对 | **算错但没报错** | 加载时拒绝 | 运行时报错 |
|---|---:|---:|---:|---:|
| moon_onnx 0.2.0 | 427 | **0** | 1,361 | 4 ¹ |
| matrixlt 0.2.0（Scalar / Simd） | 298 / 297 | **14 / 15** | 1,369 | 111 |
| matrixlt HEAD（Scalar / Simd） | 1,107 / 1,106 | **15 / 15** ² | 632 | 38 ¹ |

¹ 含 4 个 `test_training_dropout*` 测试，它们的期望输出是随机生成的。我们在运行时报错拒绝；matrixlt 则原样返回输入。
² Simd 后端另有一个测试（`test_mish_expanded`）只在 atol 1e-4 下才算对。

**四个模型**，每个 5 组输入，与 onnxruntime 对照。moon_onnx 和 matrixlt HEAD（Scalar）在三个后端上前 5 名都是 20/20 一致，最大误差 1.5e-3，全部出现在数值为几百的 MNIST 输出上。matrixlt 0.2.0 加载不了 SqueezeNet 1.1（`UnsupportedOp(Dropout)`）。Simd 后端在 native 和 wasm-gc 上正常，在 js 上超时（6 次运行超过 120 秒）。

**速度**：ResNet-18，每张图的毫秒数，单线程，release 构建：

| | native | wasm-gc | js |
|---|---:|---:|---:|
| moon_onnx 0.2.0 | 388 | **547** | **1,213** |
| matrixlt 0.2.0 Scalar / Simd | 1,038 / 140 | 872 / 560 | 3,468 / 超时 |
| matrixlt HEAD Scalar / Simd | 417 / **101** | 1,045 / 672 | 2,157 / 超时 |

所有数字都来自同一个对比程序，2026 年 12 月下旬在同一台机器上测得。js 上 Simd 的超时来自第一次测量（2026-12-17），没有重测。其他模型见[速度](#速度)一节。

**matrixlt 领先的地方**
- **native 上的速度。** HEAD 开启 SIMD 后，ResNet-18 比 moon_onnx 快约 4 倍（101 毫秒对 388 毫秒）。不开 SIMD 时，两者速度相当（417 毫秒对 388 毫秒）。
- **native 以外的 MobileNetV2。** HEAD 在 js 上（Scalar，317 毫秒对 407 毫秒）和 wasm-gc 上（Simd，126 毫秒对 133 毫秒）稍快。
- **覆盖范围。** HEAD 算对 1,107 个官方测试，我们是 427 个。它覆盖了 113 个我们拒绝的算子类别，包括注意力、LayerNormalization、RMSNorm、Resize、ConvTranspose、量化、LSTM 和 int8 张量。它还有 AOT 编译器，我们没有。

**moon_onnx 领先的地方**
- **不会悄悄算错。** 1,792 个官方测试里，moon_onnx 没有一次在不报错的情况下给出错误结果：凡是算不对的，都会被拒绝，并指出是哪个节点。matrixlt 有 15 个测试不报错却返回了错误的数值或类型。这些都整理成了最小复现，见 [docs/matrixlt-findings.md](docs/matrixlt-findings.md)：
  - Resize 的几种插值模式；
  - 空集上的 ReduceMax/ReduceMin；
  - 转成 float16/bfloat16 的 Cast，输出却是 float32；
  - `storage_order=1` 时 MaxPool 的 Indices；
  - 按块的 DequantizeLinear；
  - 以及仅在 0.2.0 中出现的：池化的 `ceil_mode`、AveragePool 的 dilations、min > max 时的 Clip。
- **装到的就是测过的。** mooncakes.io 上的包，就是 CI 在 Linux、macOS、Windows 上测试的同一份代码。matrixlt 发布的 0.2.0 和它 GitHub 上的 HEAD 不同：加载不了 SqueezeNet，官方测试里有 111 个运行时报错。
- **wasm-gc 和 js。** 跑 ResNet-18 时，moon_onnx 在 wasm-gc 上比 HEAD 快（547 毫秒对它 Simd 后端的 672 毫秒；0.2.0 的 Simd 是 560 毫秒，两者相当），在 js 上也更快（1,213 毫秒对 HEAD Scalar 的 2,157 毫秒；它的 Simd 后端超时）。我们在每个后端上都是同样的普通循环，所以 js 上没有超时。

moon_onnx 的后续计划，来自 matrixlt 能算对、我们却拒绝的算子：
- 常用的视觉和 Transformer 算子：LayerNormalization、Gelu、Split、其余的比较/逻辑算子、Resize、ConvTranspose、HardSigmoid/HardSwish、PRelu/Elu/Softplus、Instance/GroupNormalization、ReduceMin/ReduceL2/ReduceProd、ArgMin、TopK、Tile、Range、CumSum、GatherElements/GatherND/ScatterND、DepthToSpace、GlobalMaxPool、Floor/Ceil/Round、CastLike；
- int8 张量；
- 之后再做 LLM 用的注意力、RMSNormalization、RotaryEmbedding。

## API

```moonbit
let session = @runtime.Session::from_bytes(model_bytes)   // 不支持的模型会报错
for spec in session.inputs() {
  println(spec.to_string())                               // 例如 "data: float32[N,3,224,224]"
}
let input = @tensor.Tensor::f32([1, 3, 224, 224], pixels) // 或 @tensor.from_proto_bytes(pb)
let outputs = session.run([("data", input)])              // [(名字, Tensor)]，按图中声明的顺序
```

用 `text` 包求句向量（分词、平均池化和归一化都用 MoonBit 完成；完整程序见 `cmd/onnx_run`）：

```moonbit
let wp = @text.WordPiece::from_vocab(vocab_txt)           // BERT uncased 的 vocab.txt
let enc = wp.encode("MoonBit runs ONNX models.")          // [CLS] ... [SEP]，最多 256 个 id
let n = enc.ids.length()
let ids = @tensor.Tensor::i64([1, n], enc.ids.map(fn(i) { i.to_int64() }))
let mask = @tensor.Tensor::i64([1, n], Array::make(n, 1L))
let types = @tensor.Tensor::i64([1, n], Array::make(n, 0L))
let hidden = session.run([("input_ids", ids), ("attention_mask", mask), ("token_type_ids", types)])[0].1
let emb = @text.l2_normalize(@text.mean_pool(hidden.to_f32_array(), 0, n, 384, Array::make(n, 1)))
let score = @text.cosine_similarity(emb, other_emb)
```

错误类型是 `@graph.OnnxError`：`DecodeFailed`（protobuf 格式错误，带字节位置）、`Unsupported` / `InvalidModel`（加载时报错，指出节点）、`InvalidInput`（输入的名字、类型、维数或某一维不对）、`RuntimeFailure`（运行时出错，指出节点）。例如：

```
unsupported: node #0 'det_node' (Det): operator 'Det' is not supported
unsupported: node #0 'bn' (BatchNormalization-15): BatchNormalization with training_mode=1 is not supported
invalid input: input 'Input3' dimension 2 must be 28, got 27 (shape [1,1,27,28])
decode error: protobuf decode error at byte 3 (model.graph): length-delimited field of 9 bytes exceeds remaining 2 bytes
```

### 浏览器演示

**https://sayoi7799.github.io/moon_onnx/** ：第一个标签页是手写数字识别（MNIST）和图片分类（SqueezeNet 1.1，ImageNet 类别名），第二个标签页是**语义搜索**。运行时编译成 wasm-gc，所有计算都在网页里完成，不上传任何数据，也没有使用 onnxruntime-web。需要支持 WebAssembly GC 的浏览器（Chrome 119+、Firefox 120+、Safari 18.2+）。SqueezeNet 在浏览器里每张图约 130 毫秒。

**语义搜索：纯 MoonBit 在浏览器里本地运行文本模型，数据不出设备。** 第一次打开这个标签页时，页面下载 all-MiniLM-L6-v2（90 MB），并算出内置 40 条句子（`web/sentences.txt`）的向量。输入任意一句英文，页面列出意思最接近的 5 条、它们的余弦相似度、分词结果和耗时（Chrome 里每次约 60 毫秒）。分词、模型推理、平均池化和归一化都由 MoonBit 完成，JavaScript 只做点积。

`web/demo` 导出五个函数（`load_model`、`describe`、`run_model`、`load_vocab`、`embed_text`），参数和返回值都只有数字。字节和浮点数通过导入的回调从 JavaScript 逐个取得，因此没有 GC 对象跨越边界。`web/moon_onnx.js` 对它们做了封装：

```js
import { createRuntime, topK } from "./moon_onnx.js";
const rt = await createRuntime(await (await fetch("demo.wasm")).arrayBuffer());
const model = rt.load(new Uint8Array(await (await fetch("mnist-12.onnx")).arrayBuffer()));
const scores = rt.run(model, pixels /* Float32Array */, [1, 1, 28, 28]);
const vocab = rt.loadVocab(vocabTxtBytes);                 // Uint8Array
const { embedding, tokens } = rt.embed(textModel, vocab, "Someone is making music.");
```

在本地构建和预览（先运行 `scripts/fetch_models.py`）：`bash scripts/build_web.sh && python -m http.server -d _site 8000`。`node web/smoke_test.mjs` 会用 onnxruntime 的 MNIST 输出检查 wasm-gc 构建，并检查语义搜索的 41 个句向量和排序，Pages 工作流每次部署前都会运行它。

### 命令行示例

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

句子向量模型的文本模式：

```bash
moon run cmd/onnx_run --target native --release -- .cache/models/all-MiniLM-L6-v2.onnx "MoonBit runs ONNX models in the browser." --vocab testdata/text/vocab.txt
```

```
tokens   [CLS] moon ##bit runs on ##nx models in the browser . [SEP]
embedding [384] -0.028211134 -0.10295806 0.01648106 -0.07301441 -0.053374883 ...
```

`INPUT` 可以是二进制 PPM 或 BMP 图片（按模型的输入形状缩放和归一化），也可以是序列化的 `TensorProto`（`.pb`，原样送入模型）。选项：`--labels FILE`（每行一个类别名）、`--repeat N`、`--top K`、`--invert`（MNIST 类模型、浅色纸上写深色数字时使用）、`--vocab FILE`（文本模式：INPUT 是一句话）。其他图片格式可以这样转换：`python -c "from PIL import Image; Image.open('a.jpg').convert('RGB').save('a.ppm')"`。

## 支持的算子

版本按 `since_version` 列出。节点实际使用的版本，是不超过模型 opset 的最大 since_version。比表中更早的版本采用旧语义，在加载时被拒绝。

| 类别 | 算子（最早支持的版本） | 类型 |
|---|---|---|
| 卷积 / 池化 | Conv (1)：分组、深度可分离、dilation、`auto_pad`、1-D/2-D/3-D · MaxPool (1)：ceil_mode、dilation、Indices 输出 · AveragePool (1)：count_include_pad、ceil_mode · GlobalAveragePool (1) | float32（MaxPool 还支持 uint8） |
| 归一化 / 激活 | BatchNormalization (6，仅推理) · Relu (6) · LeakyRelu (6) · Clip (6) · Sigmoid (6) · Tanh (6) · Softmax (1) · LogSoftmax (1) · Dropout (7，推理；训练模式只支持 ratio 为 0) | float32/float64；Relu、Clip 也接受整数 |
| 线性代数 | Gemm (6) · MatMul (1) | float32 |
| 逐元素 | Add、Sub、Mul、Div (6，NumPy 广播，含 opset 6 的 `broadcast`/`axis`) · Pow (7) · Sqrt、Exp、Log、Neg、Abs (6) · Erf (9，float32/float64) · Min、Max (6) | float32、float64、int32、int64、uint8；其中 Sqrt、Exp、Log、Erf 只支持浮点，Neg 和 Pow 不支持 uint8 |
| 比较 / 选择 | Equal (7；从 11 起支持浮点和 uint8，NaN 不等于 NaN) · Where (9) | 全部 6 种 MVP 类型（Equal-7：bool、int32、int64）；Equal 输出 bool |
| 形状 | Reshape (5) · Flatten (1) · Transpose (1) · Concat (4) · Squeeze、Unsqueeze (1) · Slice (1) · Gather (1) · Shape (1) · Cast (6) · Pad (2：constant/reflect/edge/wrap) · Identity (1) · Constant (1) · ConstantOfShape (9) · Expand (8) | 全部 6 种 MVP 类型 |
| 归约 | ReduceMean、ReduceSum、ReduceMax (1，axes 可以是属性或输入) · ArgMax (1) | 数值类型（ReduceMean 不支持 uint8；ReduceMax 还支持 bool） |

张量元素类型：float32、float64、int32、int64、uint8、bool。不支持（全部在加载时拒绝）：控制流（If/Loop/Scan）、序列和 map、量化算子、字符串张量、float16 等其他类型、外部数据文件、训练模式、非默认的算子域。

## ONNX 官方 backend 测试

来源：onnx **v1.22.0** 的 `onnx/backend/test/data/node`，这是最后一个提交这些数据的版本。一个测试的所有类型和算子都在支持范围内，它就算**在 MVP 范围内**；这个标记由测试本身的内容决定（见 `scripts/gen_node_tests.py`），不是由我们的结果决定。范围外的测试，只有在加载或运行时报出 "not supported" 错误，才算**正确拒绝**。函数展开的测试（`*_expanded`）算在它所展开的算子名下。期望输出是官方的 `.pb` 文件，按官方运行器的误差标准比较（rtol 1e-3，atol 1e-7）。js、wasm-gc、native 上的结果完全相同。

<details><summary>逐算子结果（node 测试）</summary>

| 算子 | 官方测试数 | MVP 范围内 | 通过 | 正确拒绝 |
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
| **合计** | **448** | **323** | **323** | **125** |

</details>

pytorch-converted 测试（`onnx/backend/test/data/pytorch-converted`）：只用到 MVP 算子的 69 个测试，覆盖 Conv1d/2d/3d、分组、深度可分离、dilation、带步长的卷积，以及池化、填充和 BatchNorm。

<details><summary>结果（pytorch-converted）</summary>

| 主要算子 | 官方测试数 | MVP 范围内 | 通过 | 正确拒绝 |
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
| **合计** | **69** | **69** | **69** | **0** |

</details>

## 模型

| 模型 | 文件（ONNX Model Zoo） | opset | 生成工具 | 许可证 |
|---|---|---|---|---|
| MNIST | mnist-12.onnx | 12 | CNTK 2.5.1 | MIT |
| SqueezeNet 1.1 | squeezenet1.1-7.onnx | 7 | MXNet | Apache-2.0 |
| MobileNetV2 | mobilenetv2-12.onnx | 12 | PyTorch 1.8 | Apache-2.0 |
| ResNet-18 v1 | resnet18-v1-7.onnx | 8 | MXNet | Apache-2.0 |
| all-MiniLM-L6-v2（句子向量） | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` 的 onnx/model.onnx | 14 | PyTorch 2.5 | Apache-2.0（底座模型 MIT） |

与 onnxruntime 1.31.1（CPU，单线程，关闭图优化）对照，每个模型 5 组输入。误差标准是 |ours − ort| ≤ 1e-4 + 1e-3·|ort|，前 5 个类别和顺序必须完全相同。四个模型在 js、wasm-gc、native 上的结果完全一致：

| 模型 | 输入数 | Top-1 相同 | Top-5 相同（含顺序） | 最大绝对误差 | 最大相对误差 |
|---|---:|---:|---:|---:|---:|
| mnist-12 | 5 | 5/5 | 5/5 | 1.5e-3（输出值在 10³ 量级） | 2.5e-6 |
| squeezenet1.1-7 | 5 | 5/5 | 5/5 | 2.3e-5 | 7.7e-6 |
| mobilenetv2-12 | 5 | 5/5 | 5/5 | 1.5e-5 | 5.2e-4 |
| resnet18-v1-7 | 5 | 5/5 | 5/5 | 1.5e-5 | 1.9e-3 |

作为对比，onnxruntime 自己开启和关闭优化时，对同样输入的输出最多相差 1.5e-3（MNIST）和 1.3e-5（ImageNet 模型）。

**all-MiniLM-L6-v2**：40 条语料句子（`web/sentences.txt`）和 10 条查询，误差标准相同，在 js、wasm-gc、native 上：

| 检查项 | 结果 |
|---|---|
| `text` 分词器给出的 token id 与 Hugging Face tokenizers 对照 | 50/50 完全相同 |
| `last_hidden_state`（4 句） | 最大绝对误差 2.8e-6 |
| 句向量（平均池化 + L2 归一化） | 最大绝对误差 1.9e-7 |
| 6 句补齐后成批运行与逐句运行对照 | 句向量相同 |
| 每条查询按余弦相似度给语料排序 | 10/10 完全相同（全部 40 个位置） |

分词器另外单独与 Hugging Face tokenizers 0.23.3 对照了 439 个输入（多种文字的句子、重音、中日韩文字、韩文音节、emoji、控制字符和零宽字符、超长单词、截断、400 个随机字符串）：每一步的规范化结果、切词、token 和 id 都完全相同。

**为什么用这个误差标准：** 经过约 20 层的 float32 累加，单是求和顺序不同就会带来约 1e-5 的相对误差（onnxruntime 的 MLAS 内核使用 FMA 和不同的分块方式）。1e-3 相对 / 1e-4 绝对比这高两个数量级，但又远小于可能改变类别排序的差异；前 5 名的检查直接保证了这一点。

## 速度

单线程，release 构建，一张 224×224 图片（MNIST 为一张 28×28 图片），在一台 Windows 11 笔记本上测量。moon_onnx 和 matrixlt 由同一个程序计时（`bench/compare_matrixlt`，预热后 5 次平均；计时精度是 1 毫秒，所以 moon_onnx 的 MNIST 取 `onnx_run` 100 次平均）。重复测量时，native 和 wasm-gc 的差异最多约 15%，js 约 20%。

| 模型 | 后端 | moon_onnx 0.1.1 | moon_onnx 0.2.0 | matrixlt/onnx HEAD Scalar / Simd ¹ | onnxruntime 1.31.1 ² |
|---|---|---:|---:|---:|---:|
| mnist-12 | native | 0.67 ms | **0.32 ms** | 0.2 / 0.2 ms | < 0.1 ms |
| | wasm-gc | 0.60 ms | **0.35 ms** | 3.8 / 3.2 ms | |
| | js（Node 24） | 1.72 ms | **0.99 ms** | 5.2 / 100 ms | |
| squeezenet1.1-7 | native | 221 ms | **102 ms** | 89 / 27 ms | 4.7 ms |
| | wasm-gc | 204 ms | **125 ms** | 216 / 137 ms | |
| | js（Node 24） | 660 ms | **328 ms** | 345 ms / 超时 | |
| mobilenetv2-12 | native | 198 ms | **87 ms** | 85 / 27 ms | 5.1 ms |
| | wasm-gc | 190 ms | **133 ms** | 211 / 126 ms | |
| | js（Node 24） | 753 ms | **407 ms** | 317 ms / 超时 | |
| resnet18-v1-7 | native | 1,020 ms | **388 ms** | 417 / 101 ms | 23.2 ms |
| | wasm-gc | 901 ms | **547 ms** | 1,045 / 672 ms | |
| | js（Node 24） | 3,366 ms | **1,213 ms** | 2,157 ms / 超时 | |
| all-MiniLM-L6-v2 ³ | native | — | **44 ms** | 未测 | 2.4 ms |
| | wasm-gc | — | **49 ms** | | |
| | js（Node 24） | — | **116 ms** | | |

¹ 与 0.2.0 那一列在同一轮测得；只有 js 上的 Simd 是 2026-12-17 的数据（图像模型 6 次运行超过 120 秒）。0.1.1 那一列也是 2026-12-17 测的。
² CPU，单线程，开启全部图优化（`python scripts/bench_ort.py`）。
³ 一句 12 个 token 的英文，包括分词和池化（`onnx_run --vocab`，20 次平均）。0.1.1 加载不了这个模型（缺 Erf、Equal、Where）。

三个后端对示例图片的预测类别相同（285，chelsea）。

**这个版本改了什么。** 先做了性能分析：ResNet-18 上，Conv 里的矩阵乘法约占 87% 的时间，im2col 和它的内存分配约占 2.5%，BatchNormalization 只占 0.2%。
- 矩阵乘法每次调用只检查一次边界，之后的循环不再逐个元素检查，并且每读一行 B 就同时更新输出的四行。native 上 C 编译器会把内层循环自动向量化；wasm-gc 和 js 上省掉了逐元素的检查。每个输出元素的累加顺序没有变，所以结果逐位不变。
- 深度可分离卷积、二维 MaxPool/AveragePool 和 im2col 对图像内部不再做边界判断，im2col 复用同一块缓冲区，Relu/Clip 改成普通循环。结果同样逐位不变。
- Conv 和紧跟的 BatchNormalization 在加载时融合进 Conv 的权重。这会改变 ResNet-18 输出的最后几位（与 onnxruntime 的最大误差从 1.1e-5 变为 1.5e-5，前 5 名不变），速度提升在测量误差之内。
- 没有用 SIMD。MoonBit 的 `moonbitlang/core/simd` 还是实验性的，只能从字节数组加载向量。在测试用的矩阵乘法里，它在 wasm-gc 上比普通循环慢 8 倍，在 js 上（是模拟实现）慢几千倍；native 上 C 编译器已经能把普通循环向量化到同样的速度。matrixlt 的 Simd 后端也是这个规律：native 上快，js 上超时。

和 onnxruntime 剩下的差距（ResNet-18 native 上约 17 倍），主要来自它手写的 SIMD 内核：FMA、预先打包的权重和寄存器分块。

## 架构

| 包 | 作用 |
|---|---|
| `proto` | protobuf 线格式解码器和 ONNX 消息（Model/Graph/Node/Attribute/Tensor/ValueInfo） |
| `tensor` | 张量类型（每种类型一个连续缓冲区）、形状、步长、广播、TensorProto → Tensor |
| `ops` | 算子实现和注册表：加载时确定版本、校验属性和类型 |
| `graph` | 模型加载、拓扑排序、常量折叠、Conv + BatchNormalization 融合、按最后使用位置释放中间结果、执行 |
| `runtime` | 对外的 `Session` API |
| `vision` | 图片解码（PPM/BMP）、缩放/裁剪、ImageNet 归一化、top-k（示例程序使用） |
| `text` | BERT WordPiece 分词器（规范化、预切分、WordPiece、[CLS]/[SEP]），字符表由 Hugging Face tokenizers 生成；平均池化、L2 归一化、余弦相似度 |
| `fileio` | 测试和命令行工具使用的文件读取（native/wasm-gc 用 moonbitlang/x/fs；js 用 Node fs） |
| `cmd/onnx_run` | 命令行分类工具 |
| `web/demo` | 带纯数字 JS 接口的 wasm-gc 构建（浏览器演示） |
| `tests/node`、`tests/models`、`tests/edge`、`tests/text`、`tests/fuzz` | 官方 backend 测试、整模型测试（图像和文本）、边界测试、分词器与 Hugging Face tokenizers 对照、差分测试的回归图 |
| `fuzz/runner`、`fuzz/check` | 差分测试的运行程序和输出比较（不在发布包里） |

## 测试

CI（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）在 Linux、macOS、Windows 上，对 js、wasm-gc、native 三个后端分别运行 `moon check --deny-warn`、`moon build` 和 `moon test`，五个模型全部下载（有整模型测试被跳过就判为失败）。lint job 检查 `moon fmt --check`、`moon info` 不改变已提交的 `.mbti` 文件，第三方声明，以及文档里的算子表、测试合计和版本号与代码一致（`scripts/check_docs.py`）。第三个 job 重新生成全部测试数据（见下文），第四个 job 在每个后端上用 200 个随机图跑差分测试（见下一节）。改动记录见 [CHANGELOG.md](CHANGELOG.md)。

`moon test --target js|wasm-gc|native` 包括：

1. **protobuf / 张量**：解码结果与 Python `onnx` 库对照，覆盖 mnist-12、官方测试文件、一个包含所有属性和存储形式的手工模型、截断的前缀和畸形消息；TensorProto 转换与 `onnx.numpy_helper` 对照；广播与 NumPy 对照。
2. **算子**：上文的全部官方 backend node 测试和 pytorch-converted 测试。
3. **模型**：四个图像模型和 all-MiniLM-L6-v2 与 onnxruntime 对照。mnist-12 已提交在仓库里；其余三个在 `scripts/fetch_models.py` 下载之前会被跳过并给出提示。CI 会下载它们，有测试被跳过就判为失败。
4. **跨后端**：每个后端都与同一组 onnxruntime / ONNX 参考值对照。
5. **分词器**：`text` 包与 Hugging Face tokenizers 逐步对照，共 439 个输入。
6. **边界情况**：截断和损坏的模型文件（2 KB 以内的每一个前缀），不支持的算子、域、属性、数据类型和 opset，环和未定义的值，输入类型/维数/某一维/符号维度不匹配，指出节点的运行时错误，以及空张量。
7. **差分测试回归**：每个曾经暴露过 bug 的随机图（见下一节），期望输出来自 onnxruntime。

测试数据尽量以 `.mbt` 文件的形式嵌入，这样每个后端都能运行。较大的模型在测试时从磁盘读取；借助 `fileio`，wasm-gc 也能通过 moonrun 读取文件。

## 差分测试

官方测试只在少量手工挑选的用例上检查单个算子。[`scripts/fuzz_ops.py`](scripts/fuzz_ops.py) 检查没人挑过的组合：它随机生成小的 ONNX 计算图（1–3 个输入、1–6 个节点，从 48 个已支持的算子中抽取，数据类型、形状、属性、广播和 opset 11–21 都是随机的），分别用 moon_onnx（[`fuzz/runner`](fuzz/runner/main.mbt)）和 onnxruntime 1.31.1 运行，比较每一个输出。第 *i* 个图只取决于 (种子, *i*)，所以任何图都能重放。CI 每次推送都在三个后端上跑同样的 200 个图，大批量在本地跑：

```bash
python scripts/fuzz_ops.py --count 200 --backend js        # CI 跑的就是这个（另有 native、wasm-gc）
python scripts/fuzz_ops.py --count 10000 --seed 1          # 大批量，native 上约 4 分钟
python scripts/fuzz_ops.py --seed 1 --case 1234 --keep     # 重放某一个图
```

**只生成合法的图。** 图是一个节点一个节点长出来的：候选节点只有在当前部分图通过 `onnx.checker`（full check）、严格形状推断，并且 onnxruntime 能运行时才保留，否则丢弃、重新抽取。因为每个中间值都是已知的，后续节点还会避开规范未定义结果的输入：整数除以零，把 NaN/inf/越界值 Cast 成整数，越界索引，ArgMax/ReduceMax/MaxPool 里的 NaN，对空集做 ReduceMean，以及 Log、Sqrt、Pow、Div 中与 0 只差舍入误差的计算值。末位一变输出就跳变的算子（Equal、ArgMax、Cast 到整数、Where 的条件）只接收精确计算出来的输入。

**onnxruntime 报错或结果不同时怎么办。** onnxruntime 跑不了的节点在建图时就丢弃并计数，从不参与比较。浮点数按 1e-4 + 1e-3·|期望值| 比较；整数、布尔值、形状以及 NaN 和无穷的位置要求完全一致。出现不一致时，再请 ONNX 自带的参考实现（`onnx.reference`）当第三方：如果 onnxruntime 与它不同而 moon_onnx 与它一致，这个图记为 onnxruntime 的偏差，不算失败。如果某个图让 MoonBit 进程崩溃，会把它单独重跑一次，从而指出是哪一个图。

**结果。** 两批各 10,000 个图（种子 1 和 2，native，共 69,990 个节点）：比较了 19,991 个，19,960 个一致，moon_onnx 失败 0 个，另有 31 个是 onnxruntime 自己有偏差（见下表）；其余 9 个没能生成合法的图。建图过程中，346 个候选节点因不合法被丢弃，1,065 个因 onnxruntime 跑不了被丢弃。CI 那批图在 native、wasm-gc、js 上全部通过（比较 199 个，全部一致；1 个没能生成）。

**发现的 bug。** 共 6 个，全部已修复；对应的图现在是 [`tests/fuzz`](tests/fuzz) 里的回归测试（清单：[`scripts/fuzz_regressions.txt`](scripts/fuzz_regressions.txt)；详情见 [docs/bugs-found.md](docs/bugs-found.md)）。表中的图编号是发现时那一版生成器的编号；生成器之后的改动会让随机图重新编号，所以回归测试以保存下来的模型文件为准。

| Bug | 由哪个图发现 | 修复 |
|---|---|---|
| 池化核比加 padding 后的输入还大时，MaxPool/AveragePool 报错（按规范应输出 0 个值，ceil 模式下为 1 个） | 默认种子，图 27、78 | db31ea4 |
| BatchNormalization 拒绝 float64，而本 README 写着支持 | 默认种子，图 42 | 4f2e618 |
| 整数 Clip 在 min > max 时返回 min（浮点 Clip 和 onnxruntime 返回 max） | 默认种子，图 207 | 4531dd8 |
| 没有给上下界的 Clip 让 ±inf 原样通过（规范规定默认值是 lowest()/max()） | 种子 2，图 3326 | 6064a5d |
| 对长度为 0 的轴做负步长 Slice 得到长度 1：形状错误，或者越界读取导致 native 后端崩溃 | 种子 1，图 3047、2373 | fd99135 |
| 只落在 padding 里的 MaxPool 窗口输出 -inf；规范没有规定，onnxruntime 给出 lowest()，现在 moon_onnx 与之一致 | 种子 1，图 5972 | 615fe26 |

把这 6 处修复撤掉后，同一个生成器在种子 1 的 9,995 个图里有 142 个失败，其中 2 个是崩溃。

**发现的 onnxruntime 偏差**（20,000 个图中有 31 个，不算失败）：

| 偏差 | 图数 |
|---|---:|
| MaxPool/AveragePool 的核比加 padding 后的输入还大且步长大于 1：onnxruntime 把负的商向 0 取整，输出 1 个值；按规范向下取整，`onnx.reference` 和 moon_onnx 都输出 0 个 | 25，另有 1 个因此只有 onnxruntime 能跑 |
| LogSoftmax 的轴上有 NaN：onnxruntime 在其他位置返回有限值；`onnx.reference` 和 moon_onnx 整个轴都是 NaN | 3 |
| Gemm 的内侧维度为 0：onnxruntime 直接返回 C，没有乘 `beta` | 1 |
| AveragePool 的窗口只落在 padding 里（0/0，规范没有定义）：onnxruntime 给 0，`onnx.reference` 和 moon_onnx 给 NaN | 1 |

**它抓得住 bug 吗？** [`scripts/fuzz_mutants.py`](scripts/fuzz_mutants.py) 每次往 MoonBit 源码里注入一个已知 bug，跑一遍 CI 那批图（200 个，native），并跑其余的 `moon test` 作对照：

| 注入的 bug | 抓到它的随机图 | `moon test` 能否抓到 |
|---|---:|:---:|
| GEMM：m 不是 4 的倍数时，剩余行符号写错 | 29 / 199 | 能 |
| 广播：长度为 1 的维度不广播 | 36 / 199 | 能 |
| Slice：负步长时永远取不到下标 0 | 7 / 199 | **不能** |
| AveragePool：count_include_pad 忽略前侧 padding | **0 / 199** | 能 |
| Where：float32 的两个分支写反 | 12 / 199 | 能 |
| Gather：负索引差一 | 12 / 199 | 能 |

两者互补：Slice 那个 bug 能通过其余所有测试；AveragePool 那个 bug 需要的组合很少见，4,996 个随机图里只有 6 个碰到，但官方测试覆盖了它。

## 重新生成测试数据

所有期望值都来自 ONNX 官方测试数据和 onnxruntime，没有手写的。版本固定在 `scripts/requirements.txt`（onnx 1.22.0、onnxruntime 1.31.1、numpy 2.3.5、tokenizers 0.23.3、Python 3.12）。

一次全部重新生成，并与仓库中的文件比对：

```bash
PYTHON=.cache/venv/Scripts/python bash scripts/regenerate_all.sh
```

CI 的 "regenerate test data" job 每次推送都会运行它。重新生成的文件必须和仓库中的逐字节一致，只有一个例外：onnxruntime 的 float32 输出（`testdata/expected/*.pb`）在不同 CPU 上最后几位可能不同，因为 onnxruntime 会按指令集选择内核。这些文件要求相对误差在 1e-5 以内，且前 5 名相同（`scripts/compare_regenerated.py`）。

逐步运行：

```bash
py -3.12 -m venv .cache/venv
.cache/venv/Scripts/python -m pip install -r scripts/requirements.txt
.cache/venv/Scripts/python scripts/fetch_test_data.py    # onnx v1.22.0 backend 测试（校验 git SHA-1）
.cache/venv/Scripts/python scripts/fetch_models.py       # Model Zoo 模型和样例数据、all-MiniLM-L6-v2（校验 sha256）
.cache/venv/Scripts/python scripts/gen_proto_fixtures.py # proto/fixtures_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_tensor_fixtures.py
.cache/venv/Scripts/python scripts/gen_op_schemas.py     # 由 onnx.defs 生成 ops/schemas.mbt
.cache/venv/Scripts/python scripts/gen_node_tests.py     # tests/node/data_*_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_model_tests.py    # testdata/expected、tests/models/manifest_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_text_model_tests.py # testdata/expected/all-MiniLM-L6-v2、tests/models/text_manifest_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_edge_fixtures.py
.cache/venv/Scripts/python scripts/gen_text_tables.py     # 由 tokenizers 生成 text/unicode_tables.mbt
.cache/venv/Scripts/python scripts/gen_tokenizer_fixtures.py # tests/text/fixtures_wbtest.mbt
.cache/venv/Scripts/python scripts/gen_samples.py        # web/samples/*.jpg、examples/*
moon fmt                                                 # 生成的 .mbt 文件以格式化后的形式提交
bash scripts/bench.sh 5 && .cache/venv/Scripts/python scripts/bench_ort.py
```

在 Linux/macOS 上改用 `.cache/venv/bin/python`。

## 来源与许可证

moon_onnx 以 Apache-2.0 授权（见 `LICENSE`），是用 MoonBit 独立实现的，只参考了规范和可观察的行为：

- [ONNX 规范和算子文档](https://onnx.ai/onnx/operators/)以及 `onnx.proto`（Apache-2.0）定义了语义。`ops/schemas.mbt` 由 `onnx.defs` 的算子定义（名称、版本、属性列表）生成。
- onnxruntime（MIT）的行为用作模型输出的参照，没有使用它的任何代码。

仓库、mooncakes.io 发布包和浏览器演示网站还分发第三方模型和数据，它们的许可证**不能**由本项目的 Apache-2.0 替代。**[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** 逐项列出每份副本在哪里、上游（固定提交、sha256）以及上游的许可声明原文；许可证全文在 [`LICENSES/`](LICENSES/)。概要：

| 材料 | 分发位置 | 许可证 |
|---|---|---|
| `mnist-12.onnx`（ONNX Model Zoo） | 仓库 `testdata/models/`；嵌入在 `proto/fixtures_wbtest.mbt` 和 `tensor/fixtures_wbtest.mbt` 中（也在发布包里）；网站 | MIT，Copyright (c) Microsoft Corporation（CNTK）：`LICENSES/MIT-CNTK.txt` |
| ONNX backend 测试数据（onnx v1.22.0） | 仓库 `tests/node/`；部分在 proto/tensor 测试夹具中（也在发布包里） | Apache-2.0 |
| `squeezenet1.1-7.onnx`（ONNX Model Zoo） | 只在网站 | Apache-2.0 |
| `mobilenetv2-12.onnx`、`resnet18-v1-7.onnx`（ONNX Model Zoo） | 不分发（只为测试下载） | Apache-2.0 |
| `web/synset.txt`（ONNX Model Zoo） | 仓库、网站 | Apache-2.0 |
| scikit-image 示例照片（缩放后） | 仓库 `web/samples/`、`testdata/images/`、`examples/`；网站 | 公有领域 / CC0（同时附上 scikit-image 的 `LICENSE.txt`） |
| BERT uncased 词表 `vocab.txt`（all-MiniLM-L6-v2 / bert-base-uncased） | 仓库 `testdata/text/`；token 出现在 `tests/text/fixtures_wbtest.mbt` 中；网站 | Apache-2.0 |
| 分词器字符表 `text/unicode_tables.mbt`（由 Hugging Face tokenizers 生成，来自 Unicode 数据） | 仓库、发布包 | Unicode License v3：`LICENSES/Unicode-License-v3.txt` |
| `all-MiniLM-L6-v2.onnx`（sentence-transformers） | 只在网站 | Apache-2.0；底座模型 MIT，Copyright (c) Microsoft Corporation：`LICENSES/MIT-Microsoft-unilm.txt` |

每份副本都带着声明：`testdata/models/NOTICE.md`、每个生成的测试夹具文件的头部注释、mooncakes.io 发布包里的 `THIRD_PARTY_NOTICES.md` 和 `LICENSES/`，以及网站底部的链接。CI 会检查仓库里每个第三方数据文件在 THIRD_PARTY_NOTICES.md 中都有条目（`scripts/check_third_party_notices.py`）。
