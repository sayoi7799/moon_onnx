// BERT text normalization and pre-tokenization, as in Hugging Face
// tokenizers' BertNormalizer (clean_text, handle_chinese_chars,
// strip_accents, lowercase) and BertPreTokenizer. The character tables
// (unicode_tables.mbt) are generated from tokenizers itself.

///|
/// Parsed character tables, built on first use.
priv struct Tables {
  removed : FixedArray[Int32]
  space : FixedArray[Int32]
  chinese : FixedArray[Int32]
  punct : FixedArray[Int32]
  mapped : Map[Int32, String]
}

///|
let tables_cache : Ref[Tables?] = Ref(None)

///|
fn tables() -> Tables {
  match tables_cache.val {
    Some(t) => t
    None => {
      let t = {
        removed: parse_ranges(removed_ranges),
        space: parse_ranges(space_ranges),
        chinese: parse_ranges(chinese_ranges),
        punct: parse_ranges(punct_ranges),
        mapped: parse_mapped(mapped_chars),
      }
      tables_cache.val = Some(t)
      t
    }
  }
}

///|
fn hex_digit(c : Char) -> Int32 {
  match c {
    '0'..<='9' => c.to_int() - '0'.to_int()
    'a'..<='f' => c.to_int() - 'a'.to_int() + 10
    _ => abort("bad hex digit in unicode tables")
  }
}

///|
/// "lo-hi cp lo-hi ..." (hex) -> [lo0, hi0, lo1, hi1, ...]
fn parse_ranges(src : String) -> FixedArray[Int32] {
  let out : Array[Int32] = []
  let mut cur = 0
  let mut lo = -1
  let mut have = false
  let flush = fn(lo : Int32, cur : Int32) {
    if lo >= 0 {
      out.push(lo)
      out.push(cur)
    } else {
      out.push(cur)
      out.push(cur)
    }
  }
  for c in src {
    match c {
      ' ' => {
        if have {
          flush(lo, cur)
        }
        cur = 0
        lo = -1
        have = false
      }
      '-' => {
        lo = cur
        cur = 0
      }
      _ => {
        cur = cur * 16 + hex_digit(c)
        have = true
      }
    }
  }
  if have {
    flush(lo, cur)
  }
  FixedArray::from_array(out)
}

///|
/// "cp:o1,o2;cp:o1;..." (hex) -> map from code point to its normalization
fn parse_mapped(src : String) -> Map[Int32, String] {
  let out : Map[Int32, String] = Map([])
  let mut key = 0
  let mut cur = 0
  let sb = StringBuilder()
  let mut in_value = false
  let emit_char = fn(cp : Int32) { sb.write_char(Int32::unsafe_to_char(cp)) }
  for c in src {
    match c {
      ':' => {
        key = cur
        cur = 0
        in_value = true
      }
      ',' => {
        emit_char(cur)
        cur = 0
      }
      ';' => {
        emit_char(cur)
        out[key] = sb.to_string()
        sb.reset()
        cur = 0
        in_value = false
      }
      _ => cur = cur * 16 + hex_digit(c)
    }
  }
  if in_value {
    emit_char(cur)
    out[key] = sb.to_string()
  }
  out
}

///|
/// Whether `cp` lies in one of the sorted [lo, hi] pairs.
fn in_ranges(r : FixedArray[Int32], cp : Int32) -> Bool {
  let mut lo = 0
  let mut hi = r.length() / 2 - 1
  while lo <= hi {
    let mid = (lo + hi) / 2
    if cp < r[2 * mid] {
      hi = mid - 1
    } else if cp > r[2 * mid + 1] {
      lo = mid + 1
    } else {
      return true
    }
  }
  false
}

///|
/// BERT normalization of `text` (uncased): control and format characters
/// and U+FFFD are removed, whitespace becomes a space, CJK ideographs are
/// surrounded by spaces, accents are stripped (NFD without combining marks)
/// and the text is lowercased. Works character by character, like
/// tokenizers' BertNormalizer.
pub fn normalize(text : String) -> String {
  let t = tables()
  let sb = StringBuilder()
  for c in text {
    let cp = c.to_int()
    if in_ranges(t.removed, cp) {
      continue
    } else if in_ranges(t.space, cp) {
      sb.write_char(' ')
    } else if in_ranges(t.chinese, cp) {
      sb.write_char(' ')
      sb.write_char(c)
      sb.write_char(' ')
    } else if cp >= 0xAC00 && cp <= 0xD7A3 {
      // Hangul syllable: canonical decomposition into conjoining jamo
      let s = cp - 0xAC00
      sb.write_char(Int32::unsafe_to_char(0x1100 + s / 588))
      sb.write_char(Int32::unsafe_to_char(0x1161 + s % 588 / 28))
      if s % 28 != 0 {
        sb.write_char(Int32::unsafe_to_char(0x11A7 + s % 28))
      }
    } else {
      match t.mapped.get(cp) {
        Some(m) => sb.write_string(m)
        None => sb.write_char(c)
      }
    }
  }
  sb.to_string()
}

///|
/// Whether the BERT pre-tokenizer splits `c` into its own token
/// (Unicode punctuation and ASCII symbols such as `$`, `+`, `^`).
pub fn is_punctuation(c : Char) -> Bool {
  in_ranges(tables().punct, c.to_int())
}

///|
/// BERT pre-tokenization of normalized text: split on spaces (dropped) and
/// around every punctuation character (kept as a one-character word).
pub fn pre_tokenize(normalized : String) -> Array[String] {
  let words = []
  let sb = StringBuilder()
  let flush = fn() {
    if sb.to_string() != "" {
      words.push(sb.to_string())
      sb.reset()
    }
  }
  for c in normalized {
    if c == ' ' {
      flush()
    } else if is_punctuation(c) {
      flush()
      words.push(c.to_string())
    } else {
      sb.write_char(c)
    }
  }
  flush()
  words
}
