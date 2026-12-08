# 第三方材料声明（Third-party notices）

moon_onnx 本身的代码以 Apache-2.0 授权（见根目录 `LICENSE`）。项目自身的许可证不能替代第三方材料的分发条件，所以仓库、mooncakes.io 发布包和 GitHub Pages 网站中的第三方模型和数据，都在下面逐项列出：出现在哪里、上游在哪、按什么条件使用。

“分发位置”中的三个渠道：

- **仓库**：https://github.com/sayoi7799/moon_onnx
- **发布包**：mooncakes.io 上的 `sayoi7799/moon_onnx`。打包规则见 `.moonignore`：`tests/`、`testdata/`、`scripts/`、`web/`、`examples/` 不进包，本文件和 `LICENSES/` 进包。
- **网站**：https://sayoi7799.github.io/moon_onnx/，由 `scripts/build_web.sh` 生成。本文件、它的 HTML 版 `third-party-notices.html`（内容相同，页面底部有链接）和 `LICENSES/` 也会复制进网站。

许可证全文：

| 文件 | 内容 |
|---|---|
| `LICENSES/MIT-CNTK.txt` | CNTK 仓库 `LICENSE.md` 中的 MIT 许可（含版权行），原文 |
| `LICENSES/Apache-2.0.txt` | Apache License 2.0 全文，取自 https://www.apache.org/licenses/LICENSE-2.0.txt ，与 ONNX、ONNX Model Zoo 仓库的 `LICENSE` 逐字节一致 |
| `LICENSES/ONNX-NOTICE.txt` | ONNX v1.22.0 的 `NOTICE` 文件，原文 |
| `LICENSES/scikit-image-LICENSE.txt` | scikit-image v0.26.0 的 `LICENSE.txt`，原文 |

---

## 1. MNIST 模型 mnist-12.onnx（MIT）

**是什么**：ONNX Model Zoo 中的 MNIST 手写数字分类模型，opset 12，26143 字节。

**分发位置**（共三处副本，外加网站）：

| 副本 | 形式 | 仓库 | 发布包 | 网站 |
|---|---|:-:|:-:|:-:|
| `testdata/models/mnist-12.onnx` | 原文件 | ✓ | — | — |
| `proto/fixtures_wbtest.mbt` | 整个模型的 base64 | ✓ | ✓ | — |
| `tensor/fixtures_wbtest.mbt` | 模型的 8 个权重张量（initializer）的 base64 | ✓ | ✓ | — |
| 网站 `models/mnist-12.onnx` | 原文件，由 `scripts/build_web.sh` 从 `testdata/models/` 复制 | — | — | ✓ |

**上游**：

- ONNX Model Zoo，提交 `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`：
  https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mnist/model/mnist-12.onnx
- sha256：`5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd`。与 Git LFS 指针中记录的 oid 一致，`testdata/models/mnist-12.onnx` 的 sha256 也相同。

**上游的原始声明**：

- 同目录的 README（https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mnist/README.md）第一行是 `<!--- SPDX-License-Identifier: MIT -->`，“License” 一节只写了 `MIT`，**没有给出版权行**。
- 同一 README 的 “Source” 一节说明，模型是按 Microsoft CNTK 教程 “CNTK 103D: Convolutional Neural Network with MNIST” 训练的。
- CNTK 仓库以 MIT 授权。`LICENSE.md`（https://github.com/microsoft/CNTK/blob/10a8ffcf50d7b9225f3236ffcfdc422b2014fb92/LICENSE.md）中的版权行是：`Copyright (c) Microsoft Corporation.  All rights reserved.`

因为 Model Zoo 没有给出版权人，这里采用模型来源 CNTK 的版权行。MIT 许可全文如下（与 `LICENSES/MIT-CNTK.txt` 相同，原文照录）：

```
Copyright (c) Microsoft Corporation.  All rights reserved.  
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: 

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. 

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

---

## 2. ONNX 官方 backend 测试数据（Apache-2.0）

**是什么**：ONNX 官方单算子测试和 PyTorch 转换测试，每个测试包含模型 `model.onnx` 和输入输出 `.pb` 文件，均原样以 base64 嵌入。

**分发位置**：

| 副本 | 内容 | 仓库 | 发布包 | 网站 |
|---|---|:-:|:-:|:-:|
| `tests/node/data_*_wbtest.mbt` | 435 个 node 测试和 69 个 pytorch-converted 测试的全部文件 | ✓ | — | — |
| `proto/fixtures_wbtest.mbt` | 3 个 node 测试模型、5 个测试张量 | ✓ | ✓ | — |
| `tensor/fixtures_wbtest.mbt` | 8 个测试张量 | ✓ | ✓ | — |

**上游**：

- ONNX，标签 v1.22.0，提交 `2bb50465112feca9003e1ed654d77f01ff1415ca`：
  - https://github.com/onnx/onnx/tree/2bb50465112feca9003e1ed654d77f01ff1415ca/onnx/backend/test/data/node
  - https://github.com/onnx/onnx/tree/2bb50465112feca9003e1ed654d77f01ff1415ca/onnx/backend/test/data/pytorch-converted
- `scripts/fetch_test_data.py` 下载每个文件时都核对了它在该提交中的 git blob SHA-1。

**上游的原始声明**：仓库根目录的 `LICENSE` 是 Apache License 2.0（全文见 `LICENSES/Apache-2.0.txt`）。源文件头写的是 `Copyright (c) ONNX Project Contributors` 和 `SPDX-License-Identifier: Apache-2.0`。

仓库另有 `NOTICE` 文件，原文附在 `LICENSES/ONNX-NOTICE.txt`。其中列出的是链接进 ONNX wheel 的第三方组件（abseil-cpp、protobuf、nanobind），这些组件都不在本项目复制的测试数据里。按 Apache-2.0 第 4(d) 条，与所分发内容无关的声明可以不带，这里仍原样附上，供查阅。

**同源的派生数据**：`ops/schemas.mbt`（仓库、发布包）由 `scripts/gen_op_schemas.py` 从 onnx 1.22.0 的 `onnx.defs` 算子定义生成，内容是算子名、版本号、属性名和输入输出个数，来源同上，Apache-2.0。

---

## 3. SqueezeNet 1.1 模型 squeezenet1.1-7.onnx（Apache-2.0）

**分发位置**：不在仓库里，也不在发布包里。

- **网站**：`models/squeezenet1.1-7.onnx`，供浏览器演示中的图片分类使用。`scripts/build_web.sh` 从 `.cache/models/` 复制进去。
- 本地和 CI 中由 `scripts/fetch_models.py` 下载到 `.cache/models/`。

**上游**：

- ONNX Model Zoo，提交 `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`：
  https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
- sha256：`1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088`，下载时校验。

**上游的原始声明**：同目录 README 第一行是 `<!--- SPDX-License-Identifier: Apache-2.0 -->`，“License” 一节写 `Apache 2.0`。全文见 `LICENSES/Apache-2.0.txt`，随网站一起分发。

---

## 4. MobileNetV2 与 ResNet-18 模型（Apache-2.0，不分发）

| 文件 | sha256 | 上游 |
|---|---|---|
| mobilenetv2-12.onnx | `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` | https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx |
| resnet18-v1-7.onnx | `4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c` | https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/resnet/model/resnet18-v1-7.onnx |

**分发位置**：无。这两个模型只在 CI 和本地由 `scripts/fetch_models.py` 下载到 `.cache/models/`（已被 `.gitignore` 排除），用于测试，不进仓库、发布包或网站。

同样只下载、不分发的，还有 Model Zoo 四个模型的 `.tar.gz` 样例数据（`test_data_set_*`）。

**上游的原始声明**：两个模型各自的 README 第一行都是 `<!--- SPDX-License-Identifier: Apache-2.0 -->`，“License” 一节写 `Apache 2.0`。

---

## 5. ImageNet 类别名称 web/synset.txt（Apache-2.0）

**是什么**：ImageNet 1000 个类别的编号和名称，浏览器演示用它显示分类结果。

**分发位置**：仓库 `web/synset.txt`；网站 `synset.txt`。不在发布包里。

**上游**：

- ONNX Model Zoo，提交 `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`：
  https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt
- sha256：`acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355`，原样复制，未改动。

**上游的原始声明**：文件本身没有许可声明，适用 ONNX Model Zoo 仓库根目录的 `LICENSE`，即 Apache License 2.0（全文见 `LICENSES/Apache-2.0.txt`）。

---

## 6. scikit-image 示例照片（公有领域 / CC0）

**是什么**：scikit-image 自带的 4 张示例照片。本项目只分发缩小或裁剪后的副本，不分发原图。

**分发位置**：

| 副本 | 形式 | 仓库 | 发布包 | 网站 |
|---|---|:-:|:-:|:-:|
| `web/samples/{astronaut,chelsea,coffee,rocket}.jpg` | 缩小到 400 像素以内的 JPEG | ✓ | — | ✓（`samples/`） |
| `testdata/images/{astronaut,chelsea,coffee,rocket}.pb` | 短边缩放到 256 后中心裁剪 224×224 的 uint8 张量 | ✓ | — | — |
| `examples/chelsea.ppm`、`examples/coffee.bmp` | 原尺寸 / 缩放到 300×200 | ✓ | — | — |

**上游**：scikit-image v0.26.0，提交 `ee0a7a3ebd9ac8c2602f40e55bc015a3c8a81ae8`，目录 https://github.com/scikit-image/scikit-image/tree/ee0a7a3ebd9ac8c2602f40e55bc015a3c8a81ae8/src/skimage/data 。原图 sha256 如下（与 pip 安装的 scikit-image 0.26.0 中的文件一致）：

| 原图 | sha256 | 上游的原始声明（`src/skimage/data/_fetchers.py` 中的说明） |
|---|---|---|
| astronaut.png | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` | 来自 NASA Great Images 数据库，“No known copyright restrictions, released into the public domain.” |
| chelsea.png | `596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb` | “No copyright restrictions.  CC0 by the photographer (Stefan van der Walt).” |
| coffee.png | `cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7` | “No copyright restrictions.  CC0 by the photographer (Rachel Michetti).” |
| rocket.jpg | `c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c` | SpaceX 拍摄，已由 SpaceX 释放到公有领域。 |

另外，scikit-image 仓库的 `LICENSE.txt` 采用 Debian copyright 格式，第一条是 `Files: *`、`Copyright: 2009-2022 the scikit-image team`、`License: BSD-3-Clause`，没有为这些图片单列条目。为保险起见，`LICENSES/scikit-image-LICENSE.txt` 附上了该文件原文，同时满足 BSD-3-Clause 保留版权与许可声明的要求。

---

## 7. 本项目自己生成的数据（非第三方，列出备查）

| 文件 | 说明 |
|---|---|
| `testdata/mnist/digit_*.pb`、`examples/digit3.ppm` | `scripts/gen_model_tests.py` 用 Pillow 的默认字体画出的数字。Pillow 12.0 的 `load_default(size=…)` 使用随附的 Aileron Regular 字体（https://dotcolon.net/fonts/aileron）。图像里只有字形的渲染结果，不包含字体文件本身 |
| `testdata/expected/**/*.pb` | onnxruntime 1.31.1 的输出：用第 1、3、4 节的模型，对第 6 节的照片、上面画的数字和 Model Zoo 样例输入（第 4 节）推理得到 |
| `tests/edge/fixtures_wbtest.mbt` | `scripts/gen_edge_fixtures.py` 用 onnx.helper 手工构造的小模型 |
| `proto/fixtures_wbtest.mbt`、`tensor/fixtures_wbtest.mbt` 中除第 1、2 节以外的部分 | 用 onnx.helper / numpy 手工构造的消息和张量 |
