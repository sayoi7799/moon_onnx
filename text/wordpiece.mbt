// WordPiece tokenization (BERT, uncased), as in Hugging Face tokenizers'
// WordPiece model with BertNormalizer, BertPreTokenizer and the
// "[CLS] A [SEP]" post-processor.

///|
pub suberror TextError {
  /// The vocabulary is unusable (for example a special token is missing).
  InvalidVocab(String)
}

///|
pub impl Show for TextError with fn output(self, logger) {
  match self {
    InvalidVocab(m) => logger.write_string("invalid vocabulary: \{m}")
  }
}

///|
/// A WordPiece tokenizer with its vocabulary.
pub struct WordPiece {
  priv vocab : Map[String, Int32]
  priv tokens : Array[String]
  priv unk_id : Int32
  priv cls_id : Int32
  priv sep_id : Int32
  priv pad_id : Int32
  /// Words longer than this (in code points) become [UNK]. 100 for BERT.
  max_input_chars_per_word : Int32
}

///|
/// Builds a tokenizer from the contents of a BERT `vocab.txt`: one token per
/// line, the line number being its id. The vocabulary must contain [UNK],
/// [CLS], [SEP] and [PAD].
pub fn WordPiece::from_vocab(
  vocab_txt : String,
  max_input_chars_per_word~ : Int32 = 100,
) -> WordPiece raise TextError {
  let vocab : Map[String, Int32] = Map([])
  let tokens = []
  let sb = StringBuilder()
  let add = fn(line : String) {
    // like tokenizers, ignore trailing whitespace (\r of CRLF files)
    let tok = line.trim_end(chars=" \t\r").to_owned()
    vocab[tok] = tokens.length()
    tokens.push(tok)
  }
  for c in vocab_txt {
    if c == '\n' {
      add(sb.to_string())
      sb.reset()
    } else {
      sb.write_char(c)
    }
  }
  if sb.to_string() != "" {
    add(sb.to_string())
  }
  let id = fn(t : String) raise TextError {
    match vocab.get(t) {
      Some(i) => i
      None => raise InvalidVocab("the special token \{t} is missing")
    }
  }
  {
    vocab,
    tokens,
    unk_id: id("[UNK]"),
    cls_id: id("[CLS]"),
    sep_id: id("[SEP]"),
    pad_id: id("[PAD]"),
    max_input_chars_per_word,
  }
}

///|
/// Number of tokens in the vocabulary.
pub fn WordPiece::vocab_size(self : WordPiece) -> Int32 {
  self.tokens.length()
}

///|
/// Id of a token, if it is in the vocabulary.
pub fn WordPiece::token_to_id(self : WordPiece, token : String) -> Int32? {
  self.vocab.get(token)
}

///|
/// Token of an id, if it is in range.
pub fn WordPiece::id_to_token(self : WordPiece, id : Int32) -> String? {
  if id >= 0 && id < self.tokens.length() {
    Some(self.tokens[id])
  } else {
    None
  }
}

///|
/// Id of the padding token ([PAD]).
pub fn WordPiece::pad_id(self : WordPiece) -> Int32 {
  self.pad_id
}

///|
/// Splits one pre-tokenized word into the longest vocabulary pieces from the
/// left ("##" marks a continuation). A word that cannot be split, or that is
/// longer than max_input_chars_per_word, becomes a single [UNK].
fn WordPiece::split_word(
  self : WordPiece,
  word : String,
  out : Array[Int32],
) -> Unit {
  let chars = word.iter().collect()
  let n = chars.length()
  if n > self.max_input_chars_per_word {
    out.push(self.unk_id)
    return
  }
  let pieces = []
  let mut start = 0
  while start < n {
    let mut end = n
    let mut found = -1
    while start < end {
      let sb = StringBuilder()
      if start > 0 {
        sb.write_string("##")
      }
      for i in start..<end {
        sb.write_char(chars[i])
      }
      match self.vocab.get(sb.to_string()) {
        Some(id) => {
          found = id
          break
        }
        None => end -= 1
      }
    }
    if found < 0 {
      out.push(self.unk_id)
      return
    }
    pieces.push(found)
    start = end
  }
  out.append(pieces)
}

///|
/// Token ids of `text` without special tokens: normalize, pre-tokenize,
/// then WordPiece on every word.
pub fn WordPiece::tokenize_ids(self : WordPiece, text : String) -> Array[Int32] {
  let ids = []
  for word in pre_tokenize(normalize(text)) {
    self.split_word(word, ids)
  }
  ids
}

///|
/// Tokens of `text` without special tokens.
pub fn WordPiece::tokenize(self : WordPiece, text : String) -> Array[String] {
  self.tokenize_ids(text).map(fn(i) { self.tokens[i] })
}

///|
/// The model input for one sentence: "[CLS] tokens [SEP]".
pub struct Encoding {
  /// Token ids, including [CLS] and [SEP].
  ids : Array[Int32]
  /// The same tokens as strings.
  tokens : Array[String]
}

///|
/// Encodes one sentence as "[CLS] tokens [SEP]", keeping at most
/// `max_length` ids in total (longer token lists are truncated before
/// [SEP]). 256 is the sequence length all-MiniLM-L6-v2 was trained with.
pub fn WordPiece::encode(
  self : WordPiece,
  text : String,
  max_length~ : Int32 = 256,
) -> Encoding {
  let body = self.tokenize_ids(text)
  let keep = if max_length - 2 < 0 { 0 } else { max_length - 2 }
  let ids = [self.cls_id]
  for i, id in body {
    if i >= keep {
      break
    }
    ids.push(id)
  }
  ids.push(self.sep_id)
  { ids, tokens: ids.map(fn(i) { self.tokens[i] }), }
}
