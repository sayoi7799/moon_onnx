# moon_onnx vs matrixlt/onnx

A reproducible side-by-side comparison. It is not part of the published
package (`.moonignore` excludes `bench/`) and is not run by `moon test`.

```bash
.cache/venv/Scripts/python scripts/fetch_test_data.py --all   # all 1765 node tests + 82 pytorch-converted
.cache/venv/Scripts/python scripts/fetch_models.py
.cache/venv/Scripts/python bench/compare_matrixlt/test_run.py # self-test of the comparison logic
.cache/venv/Scripts/python bench/compare_matrixlt/run.py      # writes bench/results/*.csv (hours on js)
.cache/venv/Scripts/python bench/compare_matrixlt/report.py   # bench/results/summary.md, docs/matrixlt-findings.md
.cache/venv/Scripts/python bench/compare_matrixlt/repro.py head test_reduce_max_empty_set
```

- `cmd/compare` (MoonBit): runs one model with one engine (`ours`, `mt-scalar`,
  `mt-simd`) and prints its outputs. Every engine runs in its own process, so a
  crash or hang cannot affect the others.
- matrixlt/onnx versions: `published` uses 0.2.0 from mooncakes.io; `head` uses
  github.com/matrixlt/moon-onnx at commit 7e8c535, cloned into
  `.cache/matrixlt-head`. `run.py` writes a temporary `moon.work` at the
  repository root (gitignored, deleted after each build) so the harness builds
  against the chosen version.
- Comparison: official expected outputs, rtol 1e-3 / atol 1e-7 (the official
  runner's tolerance), and also rtol 1e-3 / atol 1e-4 (matrixlt's own
  conformance tolerance). Dtype and shape must match.
- Model results are written row by row, so an interrupted run resumes where it
  stopped.
- matrixlt/onnx (Apache-2.0) is downloaded at run time and not redistributed.
