"""CI check: every third-party data file in the repository is covered by
THIRD_PARTY_NOTICES.md, and the notices travel with the copies.

1. Every tracked data file (models, tensors, images, label lists, and the
   generated .mbt files that embed such data) must match a path or glob
   written in backticks in THIRD_PARTY_NOTICES.md.
2. Every file in LICENSES/ is referenced by THIRD_PARTY_NOTICES.md, and every
   LICENSES/... path it references exists.
3. Each .onnx file under testdata/ has a NOTICE.md next to it, and the
   generated fixture files that embed mnist-12.onnx carry the MIT notice.

Run: python scripts/check_third_party_notices.py   (standard library only)
"""

import fnmatch
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTICES = "THIRD_PARTY_NOTICES.md"

DATA_EXTENSIONS = (".onnx", ".pb", ".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".gif")
DATA_NAMES = ("synset.txt", "vocab.txt")
EMBEDDING_MBT = (
    "*/fixtures_wbtest.mbt",
    "tests/node/data_*_wbtest.mbt",
    "ops/schemas.mbt",
    "text/unicode_tables.mbt",
)
MNIST_COPIES = ("proto/fixtures_wbtest.mbt", "tensor/fixtures_wbtest.mbt")


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line]


def is_data_file(path):
    name = os.path.basename(path)
    return (
        path.lower().endswith(DATA_EXTENSIONS)
        or name in DATA_NAMES
        or any(fnmatch.fnmatch(path, p) for p in EMBEDDING_MBT)
    )


def expand_braces(pattern):
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out += expand_braces(pattern[: m.start()] + alt + pattern[m.end() :])
    return out


def notice_patterns(text):
    """File paths and globs named in the per-item sections (everything after
    the first `---`). Bare directories ("testdata/") do not count: an entry
    must name files."""
    body = text.split("\n---\n", 1)[1]
    patterns = []
    for token in re.findall(r"`([^`\s]+)`", body):
        if token.endswith("/") or "/" not in token:
            continue
        last = token.rsplit("/", 1)[1]
        if "." in last or "*" in last:
            patterns += expand_braces(token)
    return patterns


def covered(path, patterns):
    return any(p == path or fnmatch.fnmatch(path, p) for p in patterns)


def main():
    errors = []
    with open(os.path.join(ROOT, NOTICES), encoding="utf-8") as f:
        text = f.read()
    patterns = notice_patterns(text)
    files = tracked_files()

    data = [p for p in files if is_data_file(p)]
    for p in data:
        if not covered(p, patterns):
            errors.append(f"{p}: data file without an entry in {NOTICES}")

    licenses = [p for p in files if p.startswith("LICENSES/")]
    for p in licenses:
        if p not in text:
            errors.append(f"{p}: not referenced by {NOTICES}")
    for ref in set(re.findall(r"LICENSES/[A-Za-z0-9._-]+", text)):
        if not os.path.isfile(os.path.join(ROOT, ref)):
            errors.append(f"{NOTICES} references missing {ref}")

    for p in data:
        if p.startswith("testdata/") and p.endswith(".onnx"):
            notice = os.path.join(os.path.dirname(p), "NOTICE.md").replace("\\", "/")
            if notice not in files:
                errors.append(f"{p}: no {notice} next to it")
    for p in MNIST_COPIES:
        with open(os.path.join(ROOT, p), encoding="utf-8") as f:
            head = f.read(4000)
        if "LICENSES/MIT-CNTK.txt" not in head or "Copyright (c) Microsoft Corporation" not in head:
            errors.append(f"{p}: header lacks the mnist-12.onnx MIT notice")

    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print(f"ok: {len(data)} data files covered, {len(licenses)} license texts referenced")


if __name__ == "__main__":
    main()
