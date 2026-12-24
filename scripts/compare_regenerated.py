"""Compare regenerated test data with the committed files.

Every file must be byte-identical to the committed version, with one
exception: testdata/expected/**/*.pb are float32 outputs of onnxruntime,
whose CPU kernels are chosen by instruction set, so the last bits can differ
between machines. Those are compared numerically:
|new - committed| <= 1e-5 * max(1, |committed|), and the top-5 classes must
be identical (except for the random graphs in testdata/expected/fuzz/);
NaN and infinities must sit at the same positions. The largest difference
is printed.

web/synset.txt is a verbatim upstream copy and must keep its pinned sha256.

Run after the generators (scripts/regenerate_all.sh does both).
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL_TOL = 1e-5
SYNSET_SHA256 = "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355"


def git(*args, binary=False):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode()


def tensor_from_bytes(data):
    t = onnx.TensorProto()
    t.ParseFromString(data)
    return numpy_helper.to_array(t)


def main():
    errors = []
    changed = [p for p in git("diff", "--name-only").splitlines() if p]
    untracked = [p for p in git("ls-files", "--others", "--exclude-standard").splitlines() if p]
    worst = 0.0
    tolerated = 0
    for path in changed:
        if path.startswith("testdata/expected/") and path.endswith(".pb"):
            old = tensor_from_bytes(git("show", f"HEAD:{path}", binary=True)).astype(np.float64)
            with open(os.path.join(ROOT, path), "rb") as f:
                new = tensor_from_bytes(f.read()).astype(np.float64)
            if old.shape != new.shape:
                errors.append(f"{path}: shape {new.shape} != committed {old.shape}")
                continue
            # NaN and infinities (in the differential-test regressions) must
            # match exactly; finite values within the tolerance
            special = ~np.isfinite(old) | ~np.isfinite(new)
            if not np.array_equal(old[special], new[special], equal_nan=True):
                errors.append(f"{path}: NaN / infinity positions differ from the committed file")
                continue
            diff = np.where(special, 0.0, np.abs(np.where(special, 0.0, new - old)))
            limit = REL_TOL * np.maximum(1.0, np.abs(np.where(special, 0.0, old)))
            worst = max(worst, float(diff.max()) if diff.size else 0.0)
            if not np.all(diff <= limit):
                errors.append(f"{path}: max difference {diff.max():.3e} exceeds the 1e-5 relative tolerance")
            # top-5 matters for the model outputs, not for random fuzz graphs
            if not path.startswith("testdata/expected/fuzz/"):
                top_old = np.argsort(-old.reshape(-1), kind="stable")[:5].tolist()
                top_new = np.argsort(-new.reshape(-1), kind="stable")[:5].tolist()
                if top_old != top_new:
                    errors.append(f"{path}: top-5 {top_new} != committed {top_old}")
            tolerated += 1
        else:
            errors.append(f"{path}: differs from the committed file")
    generated_dirs = ("tests/", "testdata/", "proto/", "tensor/", "ops/", "text/", "web/samples/", "examples/")
    for path in untracked:
        if path.startswith(generated_dirs):
            errors.append(f"{path}: generated but not committed")
    with open(os.path.join(ROOT, "web", "synset.txt"), "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SYNSET_SHA256:
            errors.append("web/synset.txt: sha256 differs from the pinned upstream copy")
    print(f"onnxruntime outputs that differ in the last bits: {tolerated} (max abs difference {worst:.3e})")
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print("regenerated data matches the repository")


if __name__ == "__main__":
    main()
