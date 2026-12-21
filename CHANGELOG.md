# Changelog

All notable changes to moon_onnx. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Dates come from the git history.

## [Unreleased]

### Added
- Operators Erf (9), Equal (7) and Where (9). Official node tests: 448, of
  which 323 are in scope and pass (was 317), 125 correctly rejected. Erf is
  computed in Double (series below |x| = 3.5, asymptotic erfc up to 6) and
  checked against `math.erf` over [-7, 7] and special values.
- CI runs on Linux, macOS and Windows for each of the js, wasm-gc and native
  backends: `moon check --deny-warn`, `moon build` and `moon test`, with all
  four whole-model tests (none may be skipped).
- CI lint job: `moon fmt --check`, `moon info` with no change to the
  committed `.mbti` interfaces, and the third-party notices check.
- CI regenerate job: `scripts/regenerate_all.sh` rebuilds every generated
  test file with the pinned onnx 1.22.0 / onnxruntime 1.31.1 and
  `scripts/compare_regenerated.py` checks it against the repository
  (byte-identical, except onnxruntime float outputs: 1e-5 relative, same
  top-5).
- `scripts/gen_samples.py` reproduces the demo and CLI sample images.
- Chinese README (`README.zh.md`) and this changelog.
- `bench/compare_matrixlt`: side-by-side comparison with matrixlt/onnx (0.2.0
  from mooncakes.io and GitHub HEAD 7e8c535) on all 1,847 official ONNX backend
  tests and the four models on native, wasm-gc and js, each engine in its own
  process. Results in `bench/results/`, wrong results of matrixlt/onnx as
  minimal reproductions in `docs/matrixlt-findings.md`, and a measured
  comparison section in both READMEs. moon_onnx: 0 wrong results without an
  error on 1,792 runnable tests. Not part of the published package.
- `scripts/fetch_test_data.py --all` downloads every node test (for the
  comparison), and retries transient download errors.
- Conv + BatchNormalization pairs are folded into the Conv weights when a
  model is loaded, when it is safe: the Conv output is read only by the
  BatchNormalization, every weight is a float32 initializer, and the
  BatchNormalization is in inference form. Other cases run unchanged and keep
  their own validation. This changes the last bits of ResNet-18's output (max
  error against onnxruntime 1.1e-5 → 1.5e-5, same top-5).
- The browser demo shows, for every inference, its time, the average of the
  last 10 runs and the fastest run, plus a button that runs the current image
  10 more times.
- `docs/bugs-found.md`: real bugs found during development.

### Changed
- Faster kernels with bit-for-bit identical results: GEMM with one bounds
  check per call and four output rows per pass, depthwise convolution,
  2-D MaxPool/AveragePool and im2col without bounds tests inside the image,
  one reused im2col buffer, plain loops for Relu and Clip. Single thread,
  release, ResNet-18: native 1,073 → 394 ms, wasm-gc 904 → 536 ms, js
  2,857 → 1,217 ms; SqueezeNet and MobileNetV2 are 1.5–2.6× faster. Each
  kernel has a white-box test that compares it bit for bit with the old loop.
- Constants that no step reads (such as the original weights of a folded
  Conv + BatchNormalization) are no longer kept in memory.

## [0.1.1] - 2026-12-08

### Fixed
- The mooncakes.io package now contains `THIRD_PARTY_NOTICES.md` and the
  `LICENSES/` directory. Version 0.1.0 embedded data from `mnist-12.onnx`
  (MIT) and ONNX test data (Apache-2.0) in `proto/` and `tensor/` test
  fixtures without the required copyright and license notices.

### Added
- `THIRD_PARTY_NOTICES.md`: every third-party model, data file, label list
  and image, with each location in the repository, the package and the
  website, a pinned upstream link, sha256 and the upstream license statement.
- `LICENSES/`: MIT (CNTK), Apache-2.0, the ONNX `NOTICE` and the
  scikit-image license, copied from upstream.
- `testdata/models/NOTICE.md`; license headers in the generated fixtures.
- The browser demo ships the notices and links to them from the footer.
- CI check that every third-party data file has an entry in the notices.

## [0.1.0] - 2026-12-05

First release on mooncakes.io.

### Added
- Pure-MoonBit ONNX inference runtime for js, wasm-gc and native, with no
  external dependencies.
- `proto`: protobuf wire decoder and ONNX messages (raw_data and typed tensor
  storage, packed and unpacked fields, positioned decode errors).
- `tensor`: float32, float64, int32, int64, uint8 and bool tensors with
  NumPy broadcasting.
- `ops`: 46 operators. Each node resolves its operator version for opset
  1–25 from a table generated from `onnx.defs`. Unsupported operators,
  attributes and dtypes are rejected at load time, naming the node.
- `graph` / `runtime`: topological sort, constant folding, liveness-based
  release of intermediate values, and the `Session` API.
- Official ONNX backend tests (onnx v1.22.0) embedded in `moon test`: 317/317
  in-scope node tests pass, 118/118 out-of-scope tests are rejected, and
  69/69 pytorch-converted tests pass.
- Whole-model tests: MNIST, SqueezeNet 1.1, MobileNetV2 and ResNet-18, 5
  inputs each, within 1e-4 + 1e-3·|y| of onnxruntime 1.31.1, with identical
  top-5 on all three backends.
- Edge-case tests: truncated or corrupted files, unsupported features,
  input mismatches, empty tensors.
- `cmd/onnx_run`: command-line classifier (PPM/BMP images or `.pb` tensors),
  printing the top-k classes and timing.
- Browser demo on wasm-gc (handwritten digits and image classification),
  deployed to GitHub Pages.

[Unreleased]: https://github.com/sayoi7799/moon_onnx/compare/dfcfa03...HEAD
[0.1.1]: https://github.com/sayoi7799/moon_onnx/compare/13b3d4b...dfcfa03
[0.1.0]: https://github.com/sayoi7799/moon_onnx/tree/13b3d4b
