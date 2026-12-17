"""Self-test of the comparison logic in run.py (no engines needed).

Run: .cache/venv/Scripts/python bench/compare_matrixlt/test_run.py
"""

import base64
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


def out(name, arr, code):
    dims = ",".join(str(d) for d in arr.shape)
    data = base64.b64encode(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes()).decode()
    return [name, str(code), dims, data]


def ok(outs):
    return {"status": "OK", "detail": "", "outs": outs, "time": None}


def main():
    exp = np.array([1.0, 2.0, -np.inf, np.nan], np.float32)
    # identical, including -inf and NaN
    assert run.classify(ok([out("y", exp.copy(), 1)]), [exp])[0] == "PASS"
    # within rtol 1e-3
    assert run.classify(ok([out("y", exp * np.float32(1.0005), 1)]), [exp])[0] == "PASS"
    # needs atol 1e-4: official strict fails, loose passes
    small = np.array([1e-5], np.float32)
    assert run.classify(ok([out("y", small * 0, 1)]), [small])[0] == "PASS_LOOSE_ONLY"
    # clearly wrong value, wrong dtype, wrong shape
    assert run.classify(ok([out("y", exp + 1, 1)]), [exp])[0] == "WRONG"
    assert run.classify(ok([out("y", exp.astype(np.float64), 11)]), [exp])[1].startswith("dtype")
    assert run.classify(ok([out("y", exp.reshape(2, 2), 1)]), [exp])[1].startswith("shape")
    # integers compare exactly
    ints = np.array([16, 8], np.int64)
    assert run.classify(ok([out("i", ints, 7)]), [ints])[0] == "PASS"
    assert run.classify(ok([out("i", ints[::-1].copy(), 7)]), [ints])[0] == "WRONG"
    # missing outputs and errors pass through
    assert run.classify(ok([]), [exp])[0] == "WRONG"
    assert run.classify({"status": "REJECTED", "detail": "x", "outs": [], "time": None}, [exp])[0] == "REJECTED"
    print("comparison logic ok")


if __name__ == "__main__":
    main()
