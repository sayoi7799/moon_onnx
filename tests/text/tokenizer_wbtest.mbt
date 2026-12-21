// The text package's BERT tokenizer must reproduce Hugging Face tokenizers
// token for token (fixtures from scripts/gen_tokenizer_fixtures.py).

///|
fn load_vocab() -> @text.WordPiece raise {
  @text.WordPiece::from_vocab(
    @utf8.decode(@fileio.read_file("testdata/text/vocab.txt")[:]),
  )
}

///|
test "vocabulary of all-MiniLM-L6-v2 / bert-base-uncased" {
  let wp = load_vocab()
  assert_eq(wp.vocab_size(), 30522)
  assert_eq(wp.token_to_id("[PAD]"), Some(0))
  assert_eq(wp.token_to_id("[CLS]"), Some(101))
  assert_eq(wp.id_to_token(102), Some("[SEP]"))
}

///|
test "tokenization matches Hugging Face tokenizers on every fixture" {
  let wp = load_vocab()
  let mut failures = 0
  let report = StringBuilder()
  for i, case_ in tokenizer_cases {
    let (input, normalized, words, tokens, ids) = case_
    let stage = if @text.normalize(input) != normalized {
      "normalize"
    } else if @text.pre_tokenize(normalized) != words {
      "pre_tokenize"
    } else {
      let enc = wp.encode(input)
      if enc.tokens != tokens {
        "tokens"
      } else if enc.ids != ids {
        "ids"
      } else {
        ""
      }
    }
    if stage != "" {
      failures += 1
      if failures <= 5 {
        report.write_string(
          "case \{i} differs at \{stage}: input \{input.escape()}\n",
        )
      }
    }
  }
  println(
    "TOKENIZER-CASES \{tokenizer_cases.length()} compared, \{failures} differ",
  )
  assert_eq(failures, 0, msg=report.to_string())
}

///|
test "a vocabulary without [UNK] is rejected" {
  let r = try {
    ignore(@text.WordPiece::from_vocab("[PAD]\n[CLS]\n[SEP]\nhello\n"))
    ""
  } catch {
    e => Show::to_string(e)
  }
  assert_true(r.contains("[UNK]"), msg=r)
}
