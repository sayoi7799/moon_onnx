"""Compare moon_onnx with matrixlt/onnx on the same tests and models.

Variants of matrixlt/onnx:
  published  matrixlt/onnx 0.2.0 from mooncakes.io (what `moon add` installs)
  head       github.com/matrixlt/moon-onnx at commit 7e8c535 (2026-11-29),
             the code its README numbers refer to (also versioned 0.2.0)

Each variant is built through a temporary moon.work at the repository root
(gitignored, removed afterwards); the harness (cmd/compare) is the same.

What is run, every engine in its own process (crash / timeout isolated):
  1. all onnx v1.22.0 backend node tests (1765) and pytorch-converted tests (82),
     test_data_set_0, compared with the official expected outputs;
  2. the 4 models x 5 inputs of tests/models against the onnxruntime outputs in
     testdata/expected, on native, wasm-gc and js, plus timing.

Requires: scripts/fetch_test_data.py --all, scripts/fetch_models.py, the
pinned Python environment (scripts/requirements.txt), git, node.
Results go to bench/results/.

Run: .cache/venv/Scripts/python bench/compare_matrixlt/run.py [--skip-tests] [--skip-models]
         [--tests-engines ours] [--skip-js-simd]

--tests-engines A,B  rerun the official tests for these engines only and keep the
                     other columns of official_tests.csv (for unchanged versions)
--skip-js-simd       do not rerun the matrixlt Simd backend on js (it times out)
"""

import base64
import concurrent.futures as cf
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(ROOT, ".cache")
RESULTS = os.path.join(ROOT, "bench", "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

MT_REPO = "https://github.com/matrixlt/moon-onnx.git"
MT_COMMIT = "7e8c535"
MT_PACKAGES = ["tensor", "ml_kernels", "onnx_proto", "nn_ir", "onnx"]
TIMEOUT = 120
STRICT = (1e-3, 1e-7)  # rtol, atol of onnx.backend.test.runner
LOOSE = (1e-3, 1e-4)  # the atol matrixlt's own conformance runner uses
NP_DTYPES = {1: np.float32, 2: np.uint8, 3: np.int8, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64}


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


# ------------------------------------------------------------------ build


def ensure_head_checkout():
    dest = os.path.join(CACHE, "matrixlt-head")
    if not os.path.isdir(os.path.join(dest, ".git")):
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", MT_REPO, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "-q", MT_COMMIT], check=True)
    return dest


def workspace(variant):
    members = [".", "./bench/compare_matrixlt"]
    if variant == "head":
        head = ensure_head_checkout()
        members += [os.path.join(head, "packages", p).replace("\\", "/") for p in MT_PACKAGES]
    return "members = [\n" + "".join(f'  "{m}",\n' for m in members) + "]\n"


def build(variant, target):
    """Build the harness for one variant/backend; returns the artifact path."""
    work = os.path.join(ROOT, "moon.work")
    with open(work, "w") as f:
        f.write(workspace(variant))
    try:
        tdir = os.path.join(CACHE, "bench-build", variant)
        r = sh(["moon", "build", "--release", "--target", target, "--target-dir", tdir,
                "bench/compare_matrixlt/cmd/compare"])
        if r.returncode != 0:
            raise RuntimeError(f"build {variant}/{target} failed:\n{r.stdout}\n{r.stderr}")
        m = re.search(r"(\S+\.(?:exe|js|wasm))\s*$", r.stdout.strip(), re.M) or re.search(
            r"(\S+compare(?:\.exe)?)\s*$", r.stdout.strip(), re.M)
        path = m.group(1) if m else None
        if not path or not os.path.exists(path):
            raise RuntimeError(f"no artifact in build output:\n{r.stdout}")
        return path
    finally:
        os.remove(work)


def command(artifact, args):
    if artifact.endswith(".js"):
        return ["node", artifact, *args]
    if artifact.endswith(".wasm"):
        return ["moonrun", artifact, "--", *args]
    return [artifact, *args]


def run_harness(artifact, args):
    try:
        r = subprocess.run(command(artifact, args), cwd=ROOT, capture_output=True, text=True,
                           timeout=TIMEOUT, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "detail": f"> {TIMEOUT} s", "outs": [], "time": None}
    status, detail, outs, tm = None, "", [], None
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if parts[0] == "STATUS":
            status, detail = parts[1], parts[2] if len(parts) > 2 else ""
        elif parts[0] == "OUT":
            outs.append(parts[1:])
        elif parts[0] == "TIME":
            tm = (float(parts[1]), float(parts[2]))
    if status is None:
        tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
        return {"status": "CRASH", "detail": f"exit {r.returncode}: " + " | ".join(tail)[:300], "outs": [], "time": None}
    return {"status": status, "detail": detail[:300], "outs": outs, "time": tm}


# ------------------------------------------------------------------ data


def write_raw(arr, dtype_code, path):
    with open(path, "wb") as f:
        f.write(b"MTEN")
        f.write(np.int32(dtype_code).tobytes())
        f.write(np.int32(arr.ndim).tobytes())
        f.write(np.asarray(arr.shape, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes())


def decode_out(out):
    name, dtype, dims, data = out
    if dtype in ("MISSING", "UNREADABLE"):
        return name, None, dtype
    code = int(dtype)
    shape = [int(d) for d in dims.split(",")] if dims else []
    arr = np.frombuffer(base64.b64decode(data), dtype=np.dtype(NP_DTYPES[code]).newbyteorder("<"))
    return name, arr.reshape(shape), code


def compare(actual, expected, tol):
    rtol, atol = tol
    if actual.dtype != expected.dtype:
        return f"dtype {actual.dtype} != expected {expected.dtype}"
    if actual.shape != expected.shape:
        return f"shape {list(actual.shape)} != expected {list(expected.shape)}"
    if expected.dtype.kind == "f":
        ok = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    else:
        ok = actual == expected
    if ok.all():
        return None
    i = int(np.flatnonzero(~ok.reshape(-1))[0])
    a, e = actual.reshape(-1)[i], expected.reshape(-1)[i]
    return f"element {i}: got {a!r}, expected {e!r} ({int((~ok).sum())} of {ok.size} differ)"


def is_tensor_type(tp):
    return tp.WhichOneof("value") == "tensor_type"


def prepare_case(test_dir, case_dir):
    """Raw inputs for the harness; None if the test has non-tensor I/O."""
    model = onnx.load(os.path.join(test_dir, "model.onnx"), load_external_data=False)
    g = model.graph
    inits = {t.name for t in g.initializer}
    ins = [v for v in g.input if v.name not in inits]
    if not all(is_tensor_type(v.type) for v in list(ins) + list(g.output)):
        return None
    ds = os.path.join(test_dir, "test_data_set_0")
    os.makedirs(case_dir, exist_ok=True)
    paths = []
    for i in range(len(ins)):
        pb = os.path.join(ds, f"input_{i}.pb")
        if not os.path.exists(pb):
            break
        t = onnx.load_tensor(pb)
        if t.data_type == onnx.TensorProto.STRING:
            return None
        raw = os.path.join(case_dir, f"input_{i}.raw")
        if not os.path.exists(raw):
            write_raw(numpy_helper.to_array(t), t.data_type, raw)
        paths.append(raw)
    expected = []
    for i in range(len(g.output)):
        pb = os.path.join(ds, f"output_{i}.pb")
        if not os.path.exists(pb):
            break
        expected.append(numpy_helper.to_array(onnx.load_tensor(pb)))
    return paths, expected


# ------------------------------------------------------------------ official tests


def classify(res, expected):
    """PASS / PASS_LOOSE_ONLY / WRONG / REJECTED / RUN_ERROR / CRASH / TIMEOUT."""
    if res["status"] != "OK":
        return res["status"], res["detail"]
    if len(res["outs"]) < len(expected):
        return "WRONG", f"{len(res['outs'])} outputs, expected {len(expected)}"
    strict_fail = loose_fail = None
    for out, exp in zip(res["outs"], expected):
        name, arr, info = decode_out(out)
        if arr is None:
            return "WRONG", f"output '{name}': {info}"
        strict_fail = strict_fail or compare(arr, exp, STRICT)
        loose_fail = loose_fail or compare(arr, exp, LOOSE)
    if not strict_fail:
        return "PASS", ""
    if not loose_fail:
        return "PASS_LOOSE_ONLY", strict_fail
    return "WRONG", loose_fail


def official_tests(artifacts):
    with open(os.path.join(CACHE, "node_families_all.json")) as f:
        families = json.load(f)
    with open(os.path.join(CACHE, "node_ops.json")) as f:
        mvp_family = json.load(f)
    tests = [("node", t, families.get(t) or "(multi-node)") for t in sorted(families)]
    for d in sorted(glob.glob(os.path.join(CACHE, "pytorch-converted", "test_*"))):
        tests.append(("pytorch-converted", os.path.basename(d), "(pytorch-converted)"))
    jobs = []
    for kind, name, fam in tests:
        prepared = prepare_case(os.path.join(CACHE, kind, name), os.path.join(CACHE, "bench-cases", kind, name))
        jobs.append((kind, name, fam, prepared))
    rows = []

    def run_one(job):
        kind, name, fam, prepared = job
        row = {"suite": kind, "test": name, "family": fam, "mvp_family": name in mvp_family}
        if prepared is None:
            for engine in artifacts:
                row[engine] = ("NOT_TESTABLE", "non-tensor or string input/output")
            return row
        inputs, expected = prepared
        model = os.path.join(CACHE, kind, name, "model.onnx")
        for engine, (artifact, harness_engine) in artifacts.items():
            res = run_harness(artifact, ["case", harness_engine, model, *inputs])
            row[engine] = classify(res, expected)
        return row

    with cf.ThreadPoolExecutor(8) as ex:
        for i, row in enumerate(ex.map(run_one, jobs)):
            rows.append(row)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} tests", flush=True)
    return rows


# ------------------------------------------------------------------ models


def model_cases():
    from gen_model_tests import normalize  # same float32 preprocessing as the model tests

    text = open(os.path.join(ROOT, "tests", "models", "manifest_wbtest.mbt"), encoding="utf-8").read()
    q = r'\s*"([^"]+)",'
    rows = re.findall(r"\(" + q * 5 + r'\s*"[0-9a-f]+",\s*(\[[0-9, ]+\]),?\s*\)', text)
    if len(rows) != 20:
        raise RuntimeError(f"expected 20 model cases in the manifest, found {len(rows)}")
    cases = []
    for m, case, kind, inp, exp, top5 in rows:
        arr = numpy_helper.to_array(onnx.load_tensor(os.path.join(ROOT, inp)))
        if kind == "image":
            arr = normalize(arr)
        raw = os.path.join(CACHE, "bench-cases", "models", m, case + ".raw")
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        write_raw(arr.astype(np.float32), 1, raw)
        expected = numpy_helper.to_array(onnx.load_tensor(os.path.join(ROOT, exp)))
        path = os.path.join(ROOT, "testdata", "models", "mnist-12.onnx") if m == "mnist-12" else os.path.join(CACHE, "models", m + ".onnx")
        cases.append((m, case, path, raw, expected, json.loads(top5)))
    return cases


MODEL_FIELDS = ["target", "engine", "model", "case", "status", "detail", "top5_same", "max_abs", "avg_ms", "best_ms"]


def models(artifacts_by_target, runs, csv_path):
    """Writes each row to csv_path as soon as it is measured; rows already in
    the file are kept and skipped, so an interrupted run can be resumed."""
    cases = model_cases()
    done = set()
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, encoding="utf-8") as f:
            done = {(r["target"], r["engine"], r["model"], r["case"]) for r in csv.DictReader(f)}
    new_file = not done
    f = open(csv_path, "w" if new_file else "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=MODEL_FIELDS)
    if new_file:
        w.writeheader()
    for target, artifacts in artifacts_by_target.items():
        for engine, (artifact, harness_engine) in artifacts.items():
            for m, case, path, raw, expected, top5 in cases:
                if (target, engine, m, case) in done:
                    continue
                timed = case in ("chelsea", "digit_3")
                res = run_harness(artifact, ["model", harness_engine, path, raw, str(runs if timed else 0)])
                row = {"target": target, "engine": engine, "model": m, "case": case, "status": res["status"],
                       "detail": res["detail"], "top5_same": "", "max_abs": "", "avg_ms": "", "best_ms": ""}
                if res["status"] == "OK" and res["outs"]:
                    _, arr, _ = decode_out(res["outs"][0])
                    if arr is not None and arr.size == expected.size:
                        a = arr.reshape(-1).astype(np.float64)
                        e = expected.reshape(-1).astype(np.float64)
                        row["max_abs"] = float(np.max(np.abs(a - e)))
                        row["top5_same"] = np.argsort(-a, kind="stable")[:5].tolist() == top5
                    else:
                        row["status"], row["detail"] = "WRONG", "output missing or wrong size"
                if res["time"]:
                    row["avg_ms"], row["best_ms"] = res["time"]
                w.writerow(row)
                f.flush()
                print(f"  {target:7s} {engine:16s} {m:16s} {case:10s} {row['status']} top5={row['top5_same']} "
                      f"max_abs={row['max_abs']} avg_ms={row['avg_ms']}", flush=True)
    f.close()


# ------------------------------------------------------------------ main


def option(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def main():
    os.makedirs(RESULTS, exist_ok=True)
    targets = ["native", "wasm-gc", "js"]
    built = {}
    for variant in ["published", "head"]:
        for target in targets:
            print(f"building {variant}/{target}", flush=True)
            built[(variant, target)] = build(variant, target)
    engines = {
        "ours": ("published", "ours"),
        "mt-0.2.0-scalar": ("published", "mt-scalar"),
        "mt-0.2.0-simd": ("published", "mt-simd"),
        "mt-head-scalar": ("head", "mt-scalar"),
        "mt-head-simd": ("head", "mt-simd"),
    }
    if "--skip-tests" not in sys.argv:
        path = os.path.join(RESULTS, "official_tests.csv")
        only = option("--tests-engines")
        rerun = only.split(",") if only else list(engines)
        native = {e: (built[(v, "native")], h) for e, (v, h) in engines.items() if e in rerun}
        rows = official_tests(native)
        if len(rerun) < len(engines):
            with open(path, encoding="utf-8") as f:
                old = {(r["suite"], r["test"]): r for r in csv.DictReader(f)}
            for r in rows:
                for e in engines:
                    if e not in rerun:
                        o = old[(r["suite"], r["test"])]
                        r[e] = (o[f"{e}_status"], o[f"{e}_detail"])
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["suite", "test", "family", "in_moon_onnx_mvp_family", *[f"{e}_{k}" for e in engines for k in ("status", "detail")]])
            for r in rows:
                w.writerow([r["suite"], r["test"], r["family"], r["mvp_family"], *[x for e in engines for x in r[e]]])
    if "--skip-models" not in sys.argv:
        by_target = {t: {e: (built[(v, t)], h) for e, (v, h) in engines.items()
                         if not (t == "js" and e.endswith("simd") and "--skip-js-simd" in sys.argv)} for t in targets}
        models(by_target, runs=5, csv_path=os.path.join(RESULTS, "models.csv"))
    print("results in bench/results/")


if __name__ == "__main__":
    main()
