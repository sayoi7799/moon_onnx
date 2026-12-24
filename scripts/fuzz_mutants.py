"""How well do the differential tests catch bugs? Injects known bugs (one at
a time) into the MoonBit sources, runs the CI batch of scripts/fuzz_ops.py
(same seed, 200 graphs, native) and counts the graphs that fail; for
comparison it also runs the rest of the test suite (`moon test`, native)
and reports whether that fails. Every
source file is restored afterwards, also on errors or Ctrl-C.

Run: .cache/venv/Scripts/python scripts/fuzz_mutants.py [--count N]
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (description, file, original text, mutated text); the first occurrence of
# the original text is replaced.
MUTANTS = [
    ("GEMM: wrong sign in the rows left over when m is not a multiple of 4",
     "ops/gemm.mbt",
     "c.unsafe_get(crow + j) + av * b.unsafe_get(brow + j),",
     "c.unsafe_get(crow + j) - av * b.unsafe_get(brow + j),"),
    ("broadcasting: size-1 dimensions are not broadcast",
     "tensor/shape.mbt",
     "if i < offset || shape[i - offset] == 1 {",
     "if i < offset {"),
    ("Slice: with a negative step the end is clamped to 0, so index 0 is never reached",
     "ops/shape_ops.mbt",
     "e = clamp(e, -1L, dim - 1L)",
     "e = clamp(e, 0L, dim - 1L)"),
    ("AveragePool: count_include_pad ignores the begin padding",
     "ops/nn.mbt",
     "if p >= -pad_begin && p < size + pad_end {",
     "if p >= 0 && p < size + pad_end {"),
    ("Where: float32 branches swapped",
     "ops/elementwise.mbt",
     "            if cv[ic[o]] {\n              a[ix[o]]",
     "            if !cv[ic[o]] {\n              a[ix[o]]"),
    ("Gather: negative indices off by one",
     "ops/shape_ops.mbt",
     "let j = if v < 0L { v + len.to_int64() } else { v }",
     "let j = if v < 0L { v + len.to_int64() - 1L } else { v }"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--backend", default="native")
    ap.add_argument("--only", help="run only the mutants whose description contains this")
    args = ap.parse_args()
    rows = []
    for desc, rel, old, new in MUTANTS:
        if args.only and args.only not in desc:
            continue
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        if src.count(old) < 1:
            sys.exit(f"{rel}: mutation site not found for {desc!r}")
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(src.replace(old, new, 1))
            report = os.path.join(ROOT, ".cache", "fuzz_mutant.json")
            subprocess.run(
                [sys.executable, "scripts/fuzz_ops.py", "--count", str(args.count), "--backend", args.backend, "--report", report],
                cwd=ROOT, capture_output=True,
            )
            with open(report, encoding="utf-8") as f:
                r = json.load(f)
            failing = len(r["failures"])
            compared = sum(r["results"].values())
            suite = subprocess.run(
                ["moon", "test", "--target", args.backend], cwd=ROOT, capture_output=True
            ).returncode != 0
        finally:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(src)
        rows.append((desc, failing, compared, suite))
        print(f"{failing:4d} / {compared} graphs fail, moon test {'fails' if suite else 'passes'}  <- {desc}", flush=True)
    print()
    print(f"| Injected bug | Random graphs that catch it (seed 20261221) | `moon test` catches it |")
    print("|---|---:|:---:|")
    for desc, failing, compared, suite in rows:
        print(f"| {desc} | {failing} / {compared} | {'yes' if suite else 'no'} |")


if __name__ == "__main__":
    main()
