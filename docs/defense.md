# 答辩要点

对应版本 0.2.0。每个数字后面都注明了出处，可以当场打开或重跑。

## 一、工程深度

**完成了什么。** 从读取 `.onnx` 文件到输出结果，整条链路都是 MoonBit：protobuf 解码（`proto`）、张量和广播（`tensor`）、49 个算子（`ops`）、图执行（`graph`、`runtime`）、图片预处理（`vision`）和文本分词（`text`）。上层有命令行工具 `onnx_run` 和浏览器演示页。同一份代码在 js、wasm-gc、native 三个后端上运行。

**哪些场景得到验证。**

| 场景 | 验证方式 | 出处 |
|---|---|---|
| 单个算子 | ONNX 官方测试：范围内 323 个全部通过，范围外 125 个全部报错拒绝；69 个 PyTorch 转换测试全部通过 | `tests/node` |
| 图像模型 | MNIST、SqueezeNet 1.1、MobileNetV2、ResNet-18，各 5 组输入，前 5 名和顺序与 onnxruntime 完全相同 | `tests/models` |
| 文本模型 | all-MiniLM-L6-v2：50 句话的句向量在误差范围内，10 条查询对 40 条语料的排序完全相同 | `tests/models` |
| 坏文件、错误输入 | 截断和损坏的文件、不支持的特性、形状或类型不匹配、空张量 | `tests/edge` |
| 浏览器 | 手写数字识别和语义搜索的 wasm-gc 构建与 onnxruntime 对照 | `web/smoke_test.mjs` |

**哪些没做，为什么。**
- **GPU、多线程、SIMD：** 先保证结果正确，再谈速度。SIMD 试过：MoonBit 的 SIMD 库还是实验性的，在测试用的矩阵乘法里，wasm-gc 上比普通循环慢 8 倍，js 上慢几千倍。
- **量化、控制流（If/Loop/Scan）、float16、训练：** 现在的五个模型都用不到。遇到时会报错并指出节点。
- **更多算子：** LayerNormalization、Resize、Split 等还不支持，所以很多新模型跑不了。README 的对比一节列出了后续顺序。

## 二、技术攻关

**自己写 protobuf 解码。** ONNX 文件是 protobuf 格式。`proto` 直接解析字节，张量的两种存储方式（`raw_data` 和按类型分字段）都支持。文件损坏时报出出错的字节位置。测试把一个模型 2 KB 以内的每一个截断长度都试了一遍，都是正常报错，没有崩溃。

**按 opset 版本选算子语义。** 同名算子在不同版本里含义可能不同，用错了不会报错，只会算错。以 Softmax 为例：
- opset 13 之前，`axis` 默认是 1，先把输入压成二维，再对 `axis` 之后的所有维度一起归一化；
- 从 13 开始，默认是 -1，只沿这一个维度归一化。

对形状 `[2,3,4]` 的输入，旧版默认是每 12 个数加起来等于 1，新版是每 4 个数。版本表由脚本从官方 `onnx.defs` 导出（`ops/schemas.mbt`），加载时就为每个节点选定版本，实现见 `ops/reduce.mbt` 的 `prepare_softmax`。

**卷积的实现和优化。** 普通卷积先用 im2col 展开成矩阵，再做矩阵乘法；深度可分离卷积有单独的路径。优化前先做性能分析：ResNet-18 有约 87% 的时间花在卷积的矩阵乘法上，所以主要改它。边界每次调用只检查一次，每读一行就同时更新输出的四行。ResNet-18 在 native 上从 1,020 毫秒降到 388 毫秒。累加顺序没有变，因此这些内核的结果逐位不变，有测试与旧写法逐位对比（`ops/gemm_wbtest.mbt`、`ops/nn_wbtest.mbt`）。与 onnxruntime 单线程（23 毫秒）仍差约 17 倍，主要差在手写 SIMD 和权重打包。

**分词器对齐。** 模型算得再准，分词差一个 token，句向量就不对。难点是 Unicode：哪些字符算标点、怎么去重音、怎么处理中文和控制字符。做法是对每个 Unicode 码位都去问一遍 Hugging Face tokenizers，由此生成字符表（`scripts/gen_text_tables.py`）。439 个输入的每一步结果都与它一致，包括多种文字、emoji 和 400 个随机字符串（`tests/text`）。

## 三、生态增量

这个项目让 MoonBit 能直接运行通用的 ONNX 模型。只要模型用到的算子在支持的 49 个之内，不需要安装任何外部运行库，三个后端都能跑。

| 项目 | 做法 | 能跑在哪里 | 与 moon_onnx 的差别 |
|---|---|---|---|
| moon-ort 0.2.0 | 官方 ONNX Runtime 的绑定 | 只有 native | 速度和算子覆盖都是官方水平，但要先装 ONNX Runtime 的动态库，不能用于浏览器 |
| onnxruntime_web 0.1.0 | onnxruntime-web 的绑定 | 只有 js | 要另外安装官方的 onnxruntime-web；目前只支持 float32 输入输出 |
| modelhub 0.1.0 | 纯 MoonBit | native、wasm | ONNX 执行器只有 11 个算子，没有卷积和池化 |
| matrixlt/onnx | 纯 MoonBit | native、wasm、wasm-gc、js | 见下面的实测 |

前三个项目没有做过性能实测，表里只写了能从它们的包信息和源码里查到的事实。

与 matrixlt/onnx 的实测（同一台机器、同样的测试，`bench/results/summary.md`）：

| | moon_onnx 0.2.0 | matrixlt HEAD（7e8c535） | matrixlt 0.2.0（mooncakes 上的版本） |
|---|---:|---:|---:|
| 1,792 个官方测试中算对 | 427 | **1,107** | 298 |
| 算错但没有报错 | **0** | 15 | 14 |
| ResNet-18，native | 388 ms | **101 ms**（SIMD） | 140 ms（SIMD） |
| ResNet-18，wasm-gc | **547 ms** | 672 ms（SIMD） | 560 ms（SIMD） |
| ResNet-18，js | **1,213 ms** | 2,157 ms | 3,468 ms |

前两行的 matrixlt 数字是 Scalar 后端的，Simd 后端相差不超过 1 个。

**怎么说这个对比。** matrixlt 的算子更多，native 上快约 4 倍，这点要直接承认。moon_onnx 的价值在于结果可信：官方测试里算不对的一律报错，没有一个悄悄算错。

## 四、开发与验证

| 手段 | 内容 | 出处 |
|---|---|---|
| 官方测试 | 448 个单算子测试和 69 个 PyTorch 转换测试，每次提交都在三个系统、三个后端上全跑 | `tests/node`、`.github/workflows/ci.yml` |
| 整模型对照 | 五个模型与 onnxruntime 1.31.1 比较，CI 里不允许跳过 | `tests/models` |
| 差分测试 | 随机生成计算图与 onnxruntime 比较。跑了 20,000 个图，修复后没有失败；把六处修复撤掉，9,995 个图里有 142 个失败 | `scripts/fuzz_ops.py`、README"差分测试" |
| 测试本身是否有效 | 故意注入 6 个 bug，200 个随机图抓到 5 个，其中 1 个是原有测试抓不到的；漏掉的 1 个由原有测试抓到 | `scripts/fuzz_mutants.py` |
| 浏览器冒烟测试 | 网站每次部署前，用 wasm-gc 构建与 onnxruntime 的结果对照 | `web/smoke_test.mjs` |
| 第三方许可证检查 | 每个第三方数据文件都必须有来源和许可证记录，否则 CI 失败 | `scripts/check_third_party_notices.py` |
| 数据可重现 | CI 每次用固定版本的 onnx 和 onnxruntime 重新生成全部期望值，与仓库比对 | `scripts/regenerate_all.sh` |

**最有代表性的三个错误**（全部记录在 [bugs-found.md](bugs-found.md)）：

1. **Slice 越界崩溃。** 对长度为 0 的轴做负步长切片，应该得到空结果，却算出了 1 个元素：有的图形状错误，有的图越界读取，让 native 进程直接崩溃。官方测试没有这种组合，是差分测试的随机图发现的。修复：fd99135。
2. **整数 Clip 算错却不报错。** 下界大于上界时，整数版返回下界，而浮点版和 onnxruntime 返回上界。这正是本项目最想避免的一类错误，官方测试全部通过也没有发现它，所以才需要差分测试。修复：4531dd8。
3. **BatchNormalization 不接受 float64。** README 的算子表写着支持，代码却拒绝。这是文档和实现不一致，同样由差分测试发现。修复：4f2e618。之后又加了 `scripts/check_docs.py`，自动核对文档里的算子、版本和测试合计；数据类型一列目前仍靠人工核对。

## 可能被问到的不足

- **算子覆盖不大。** 49 个算子够跑现在的五个模型，新一些的 Transformer 和检测模型大多还跑不了。
- **比 onnxruntime 慢一个数量级。** ResNet-18 每张 0.39 秒，适合单张图片或短句，不适合实时视频。
- **"没有悄悄算错"只对测过的范围成立。** 差分测试就在官方测试之外找到了错误，所以它会一直留在 CI 里。
