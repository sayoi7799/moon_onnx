"""Write the README's "Minimal example" code blocks into a package directory:
the first ```moonbit block becomes moon.pkg, the second main.mbt.
Used by scripts/verify_published.sh so the README example is what gets tested.

Usage: python scripts/extract_readme_example.py README.md DEST_DIR
"""

import os
import re
import sys

readme, dest = sys.argv[1], sys.argv[2]
with open(readme, encoding="utf-8") as f:
    text = f.read()
section = text.split("## Minimal example", 1)[1].split("\n## ", 1)[0]
blocks = re.findall(r"```moonbit\n(.*?)```", section, re.S)
if len(blocks) != 2:
    sys.exit(f"README Minimal example must have two moonbit blocks, found {len(blocks)}")
os.makedirs(dest, exist_ok=True)
for name, code in zip(["moon.pkg", "main.mbt"], blocks):
    with open(os.path.join(dest, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(code)
