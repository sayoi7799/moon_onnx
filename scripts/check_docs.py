"""CI check: the documents agree with the code.

1. The operator tables of README.md and README.zh.md list exactly the
   operators in ops/registry.mbt (`min_supported_since`), each with the same
   oldest version, and the "NN operators" count at the top matches.
2. In both READMEs the rows of each official-test table add up to its total
   row, and the two languages have the same totals.
3. The newest release in CHANGELOG.md is the version in moon.mod.

Run: python scripts/check_docs.py   (standard library only)
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def registry_ops():
    body = re.search(r"let min_supported_since : Map\[String, Int32\] = \{(.*?)\n\}", read("ops/registry.mbt"), re.S)
    return {name: int(v) for name, v in re.findall(r'"(\w+)": (\d+)', body.group(1))}


def table_after(text, header):
    """Rows (lists of cells) of the first table whose header line contains `header`."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("|") and header in line), None)
    if start is None:
        sys.exit(f"table not found: {header!r}")
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip().strip("*") for c in line.strip("|").split("|")])
    return rows


def readme_ops(text, header):
    ops = {}
    for row in table_after(text, header):
        # "Conv (1)...", "Add, Sub, Mul (6, ...)", "Min、Max (6)"
        for names, version in re.findall(r"((?:[A-Z]\w+(?:, |、))*[A-Z]\w+) \((\d+)", row[1]):
            for name in re.split(r", |、", names):
                ops[name] = int(version)
    return ops


def main():
    errors = []
    code = registry_ops()
    totals = {}
    for path, ops_header, count, tests_headers in [
        ("README.md", "Operators (oldest supported version)", r"(\d+) operators\.", ["| operator |", "| defining operator |"]),
        ("README.zh.md", "算子（最早支持的版本）", r"和 (\d+) 个算子", ["| 算子 | 官方测试数", "| 主要算子 |"]),
    ]:
        text = read(path)
        listed = readme_ops(text, ops_header)
        for name in sorted(set(code) | set(listed)):
            if code.get(name) != listed.get(name):
                errors.append(f"{path}: {name}: code supports from {code.get(name)}, table says {listed.get(name)}")
        m = re.search(count, text)
        if not m or int(m.group(1)) != len(code):
            errors.append(f"{path}: says {m and m.group(1)} operators, the code has {len(code)}")
        totals[path] = []
        for header in tests_headers:
            rows = [[int(c) for c in r[1:]] for r in table_after(text, header)]
            total, sums = rows[-1], [sum(col) for col in zip(*rows[:-1])]
            if total != sums:
                errors.append(f"{path}: table {header!r}: total {total}, rows add up to {sums}")
            totals[path].append(total)
    if len({str(t) for t in totals.values()}) != 1:
        errors.append(f"official-test totals differ between languages: {totals}")

    version = re.search(r'^version = "([^"]+)"', read("moon.mod"), re.M).group(1)
    released = re.search(r"^## \[(\d[^\]]*)\]", read("CHANGELOG.md"), re.M).group(1)
    if version != released:
        errors.append(f"moon.mod is {version}, the newest release in CHANGELOG.md is {released}")

    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print(f"ok: {len(code)} operators, test totals {totals['README.md']}, version {version}")


if __name__ == "__main__":
    main()
