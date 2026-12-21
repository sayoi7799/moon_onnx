"""Generate tests/text/fixtures_wbtest.mbt: expected BERT tokenization of a
set of sentences, from Hugging Face tokenizers with all-MiniLM-L6-v2's own
tokenizer.json (padding off, truncation at 256 like sentence-transformers).

For each input it records the normalized text, the pre-tokenized words,
the tokens and the ids ([CLS] ... [SEP]). Inputs: hand-written sentences
covering accents, case, punctuation, CJK, Hangul, emoji, control
characters, very long words and truncation, plus seeded random strings
drawn from many scripts and planes.

Needs .cache/models/all-MiniLM-L6-v2-tokenizer.json (scripts/fetch_models.py).
Run: .cache/venv/Scripts/python scripts/gen_tokenizer_fixtures.py
"""

import os
import random
import sys

import tokenizers
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, ROOT, write_generated  # noqa: E402

PINNED = "0.23.3"
MAX_LENGTH = 256

SENTENCES = [
    "",
    "   ",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "MoonBit runs ONNX models in the browser.",
    "Don't stop—it's 3.14 or $9.99 (approx.)?!",
    "e-mail: someone@example.com, url: https://example.org/a?b=c&d=e#f",
    "C++, C#, F#, Node.js; x^2 + y_1 = 10% ~ 'quoted' \"double\" `tick` {brace} [bracket] <angle> | \\ /",
    "Café naïve résumé Ångström façade coöperate jalapeño Zürich Øresund Łódź",
    "Straße ÆØÅ æøå ŒUVRE œuvre ǅ ǈ ǋ ﬁ ﬂ ﬀ",
    "İstanbul ıi IJ ĳ",
    "ΟΔΥΣΣΕΥΣ ΣΑΣ σοφία Ελληνικά",
    "Москва ЁЖИК ёжик Україна",
    "中文分词测试：我爱自然语言处理。",
    "日本語のテキスト、カタカナとひらがな。",
    "한국어 문장입니다. 안녕하세요!",
    "ภาษาไทย हिन्दी العربية עברית",
    "emoji 😀 🥰 🫠 👍🏽 👨‍👩‍👧 ❤️ 🇨🇳",
    "tab\tnew\nline\r\ncarriage\u000bvt\u000cff\u0085nel",
    "zero​width‌join‍ner­soft﻿bom ls ps",
    "control\u0000null\u0001soh\u007fdel�repl",
    "nbsp ideographic　em thin space",
    "combining é ä ñ ộ",
    "Ⅳ ① ² ½ ℃ № ™ ℌ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
    "compatibility ideographs 豈 更 車",
    "unbelievably uncharacteristically antidisestablishmentarianism",
    "a" * 100,
    "b" * 101,
    "x" + "y" * 150 + " short words after a long one",
    "supercalifragilisticexpialidocious pneumonoultramicroscopicsilicovolcanoconiosis",
    "numbers 1234567890 3.141592653589793 1e-10 0x1F 1,000,000",
    "MiXeD CaSe AND ALL CAPS and lower",
    "A man is eating food.",
    "A man is riding a white horse on an enclosed ground.",
    "Two men pushed carts through the woods.",
    "How do I bake bread at home?",
    "The weather today is sunny and warm.",
    " ".join(["word"] * 300),
    " ".join(f"token{i}" for i in range(200)),
]

# Code point pools for random strings.
POOLS = [
    (0x20, 0x7E),      # ASCII
    (0xA0, 0x24F),     # Latin-1, Latin Extended
    (0x300, 0x36F),    # combining marks
    (0x370, 0x3FF),    # Greek
    (0x400, 0x4FF),    # Cyrillic
    (0x590, 0x6FF),    # Hebrew, Arabic
    (0x900, 0xDFF),    # Indic
    (0xE00, 0xEFF),    # Thai, Lao
    (0x1100, 0x11FF),  # Hangul jamo
    (0x1E00, 0x1FFF),  # Latin Extended Additional, Greek Extended
    (0x2000, 0x2BFF),  # punctuation, symbols, arrows
    (0x3000, 0x30FF),  # CJK punctuation, kana
    (0x4E00, 0x9FFF),  # CJK
    (0xAC00, 0xD7A3),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility
    (0xFB00, 0xFFFD),  # presentation forms, halfwidth, specials
    (0x10000, 0x1FFFF),  # SMP: historic scripts, math alphanumerics, emoji
    (0x20000, 0x3FFFF),  # SIP/TIP: CJK extensions
    (0xE0000, 0xE01EF),  # tags, variation selectors
    (0x0, 0x1F),       # C0 controls
    (0x80, 0x9F),      # C1 controls
]


def random_strings(n):
    rng = random.Random(20261221)
    out = []
    for _ in range(n):
        length = rng.randint(1, 24)
        chars = []
        for _ in range(length):
            if rng.random() < 0.25:
                chars.append(" ")
                continue
            lo, hi = rng.choice(POOLS)
            cp = rng.randint(lo, hi)
            if 0xD800 <= cp <= 0xDFFF:
                cp = 0x41
            chars.append(chr(cp))
        out.append("".join(chars))
    return out


def mbt_escape(s):
    """MoonBit string literal; everything outside printable ASCII is \\u{..}."""
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        else:
            out.append("\\u{%x}" % o)
    out.append('"')
    return "".join(out)


def main():
    if tokenizers.__version__ != PINNED:
        sys.exit(f"tokenizers {PINNED} required, found {tokenizers.__version__}")
    tok = Tokenizer.from_file(os.path.join(CACHE, "models", "all-MiniLM-L6-v2-tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(MAX_LENGTH)
    inputs = SENTENCES + random_strings(400)
    body = [
        "///|\n/// (input, normalized, pre-tokenized words, tokens, ids) from Hugging Face\n"
        f"/// tokenizers {PINNED}, all-MiniLM-L6-v2 tokenizer.json, truncation {MAX_LENGTH}.\n",
        "let tokenizer_cases : Array[(String, String, Array[String], Array[String], Array[Int])] = [\n",
    ]
    for s in inputs:
        norm = tok.normalizer.normalize_str(s)
        words = [w for w, _ in tok.pre_tokenizer.pre_tokenize_str(norm)]
        enc = tok.encode(s)
        body.append(
            f"  ({mbt_escape(s)}, {mbt_escape(norm)}, [{', '.join(mbt_escape(w) for w in words)}], "
            f"[{', '.join(mbt_escape(t) for t in enc.tokens)}], {enc.ids}),\n"
        )
    body.append("]\n")
    write_generated(
        os.path.join(ROOT, "tests", "text", "fixtures_wbtest.mbt"),
        "scripts/gen_tokenizer_fixtures.py",
        f"Hugging Face tokenizers {PINNED} with sentence-transformers/all-MiniLM-L6-v2 tokenizer.json (Apache-2.0)",
        ".cache/venv/Scripts/python scripts/gen_tokenizer_fixtures.py",
        "".join(body),
    )
    print(len(inputs), "inputs")


if __name__ == "__main__":
    main()
