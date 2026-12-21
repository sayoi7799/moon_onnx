"""Generate text/unicode_tables.mbt: the character tables of the BERT
tokenizer (text package), taken from Hugging Face tokenizers itself.

Every Unicode code point (except surrogates) is passed through
tokenizers' BertNormalizer (clean_text, handle_chinese_chars,
strip_accents, lowercase: the all-MiniLM-L6-v2 / bert-base-uncased
settings) and BertPreTokenizer, and classified:

  removed   normalizes to ""            (control/format characters, U+FFFD,
                                         standalone combining marks)
  space     normalizes to " "           (whitespace)
  chinese   normalizes to " c "         (CJK ideographs get spaces around them)
  mapped    normalizes to anything else (lowercase, accents stripped, ...);
            Hangul syllables are decomposed algorithmically instead
  identity  unchanged                   (not stored)

and, for the pre-tokenizer, as whitespace (split and dropped) or punctuation
(split into its own token).

The normalizer works character by character (lowercasing included: no
final-sigma rule), so these tables reproduce it exactly, apart from NFD
reordering of combining marks that are not removed (none occur in
practice); the tokenizer tests check whole strings against tokenizers.

Run: .cache/venv/Scripts/python scripts/gen_text_tables.py
"""

import os
import sys

import tokenizers
from tokenizers import normalizers, pre_tokenizers

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, mbt_string, write_generated  # noqa: E402

PINNED = "0.23.3"


def ranges(cps):
    out = []
    for cp in sorted(cps):
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return " ".join(f"{a:x}" if a == b else f"{a:x}-{b:x}" for a, b in out), len(out)


def main():
    if tokenizers.__version__ != PINNED:
        sys.exit(f"tokenizers {PINNED} required, found {tokenizers.__version__}")
    norm = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
    pre = pre_tokenizers.BertPreTokenizer()
    removed, space, chinese, ws, punct = [], [], [], [], []
    mapped = {}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        out = norm.normalize_str(c)
        if out == c:
            pass
        elif out == "":
            removed.append(cp)
        elif out == " ":
            space.append(cp)
        elif out == f" {c} ":
            chinese.append(cp)
        else:
            mapped[cp] = out
        toks = [t for t, _ in pre.pre_tokenize_str("a" + c + "a")]
        if toks == ["a", "a"]:
            ws.append(cp)
        elif toks == ["a", c, "a"]:
            punct.append(cp)
        elif toks != ["a" + c + "a"]:
            sys.exit(f"unexpected pre-tokenization of U+{cp:04X}: {toks!r}")
    # the tokenizer never sees a pre-tokenizer whitespace character other
    # than those the normalizer turns into " " or deletes (checked here)
    gone = set(space) | set(removed) | {0x20}
    leftover = [cp for cp in ws if cp not in gone]
    if leftover:
        sys.exit(f"whitespace characters the normalizer keeps: {[hex(c) for c in leftover]}")
    # after normalization the only whitespace left is " ", so the MoonBit
    # pre-tokenizer splits on " " alone
    wsset = set(ws) - {0x20}
    for cp, out in mapped.items():
        if any(ord(ch) in wsset for ch in out):
            sys.exit(f"U+{cp:04X} normalizes to whitespace inside {out!r}")
    # Hangul syllables decompose algorithmically (Unicode 3.12); the MoonBit
    # side computes them, so they are checked here and left out of the table.
    for cp in range(0xAC00, 0xD7A4):
        si = cp - 0xAC00
        want = chr(0x1100 + si // 588) + chr(0x1161 + (si % 588) // 28) + (chr(0x11A7 + si % 28) if si % 28 else "")
        if mapped.get(cp) != want:
            sys.exit(f"Hangul U+{cp:04X} does not decompose as expected: {mapped.get(cp)!r}")
        del mapped[cp]
    body = []
    stats = []
    for name, cps, doc in [
        ("removed_ranges", removed, "code points the normalizer deletes"),
        ("space_ranges", space, "code points the normalizer turns into a space"),
        ("chinese_ranges", chinese, "code points the normalizer surrounds with spaces"),
        ("punct_ranges", punct, "code points the pre-tokenizer splits into their own token"),
    ]:
        src, n = ranges(cps)
        stats.append(f"{name}: {len(cps)} code points in {n} ranges")
        body.append(f"///|\n/// Hex ranges ('lo-hi' or 'cp', space-separated): {doc}.\nlet {name} : String = {mbt_string(src)}\n\n")
    entries = ";".join(f"{cp:x}:" + ",".join(f"{ord(ch):x}" for ch in out) for cp, out in sorted(mapped.items()))
    stats.append(f"mapped: {len(mapped)} code points")
    body.append(
        "///|\n/// Other normalizations, 'cp:out1,out2,...' separated by ';' (hex).\n"
        f"let mapped_chars : String = {mbt_string(entries)}\n"
    )
    write_generated(
        os.path.join(ROOT, "text", "unicode_tables.mbt"),
        "scripts/gen_text_tables.py",
        f"Hugging Face tokenizers {PINNED} (BertNormalizer, BertPreTokenizer), probed on every code point",
        ".cache/venv/Scripts/python scripts/gen_text_tables.py",
        "".join(body),
        notice=(
            "Derived from the behaviour of Hugging Face tokenizers (Apache-2.0), which\n"
            "implements data from the Unicode Character Database. Unicode data:\n"
            "Copyright \u00a9 1991-2026 Unicode, Inc., Unicode License v3\n"
            "(LICENSES/Unicode-License-v3.txt). See THIRD_PARTY_NOTICES.md."
        ),
    )
    print("\n".join(stats))


if __name__ == "__main__":
    main()
