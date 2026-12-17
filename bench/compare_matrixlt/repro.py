"""Reproduce one official ONNX backend test with one engine and show the result
next to the expected output.

Usage: python bench/compare_matrixlt/repro.py VARIANT TEST [ENGINE]
  VARIANT  published | head        (which matrixlt/onnx to build against)
  TEST     e.g. test_reduce_max_empty_set (from .cache/node or .cache/pytorch-converted)
  ENGINE   mt-scalar (default) | mt-simd | ours
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


def main():
    variant, test = sys.argv[1], sys.argv[2]
    engine = sys.argv[3] if len(sys.argv) > 3 else "mt-scalar"
    kind = "node" if os.path.isdir(os.path.join(run.CACHE, "node", test)) else "pytorch-converted"
    test_dir = os.path.join(run.CACHE, kind, test)
    prepared = run.prepare_case(test_dir, os.path.join(run.CACHE, "bench-cases", kind, test))
    if prepared is None:
        sys.exit("test has non-tensor inputs or outputs")
    inputs, expected = prepared
    artifact = run.build(variant, "native")
    res = run.run_harness(artifact, ["case", engine, os.path.join(test_dir, "model.onnx"), *inputs])
    print("status:", res["status"], res["detail"])
    np.set_printoptions(precision=7, threshold=40)
    for out, exp in zip(res["outs"], expected):
        name, arr, info = run.decode_out(out)
        print(f"output {name}:")
        print("  got     ", info if arr is None else f"{arr.dtype}{list(arr.shape)} {arr.reshape(-1)[:12]}")
        print("  expected", f"{exp.dtype}{list(exp.shape)} {exp.reshape(-1)[:12]}")
    print("verdict:", run.classify(res, expected))


if __name__ == "__main__":
    main()
