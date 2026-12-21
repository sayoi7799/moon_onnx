// all-MiniLM-L6-v2 sentence embeddings against onnxruntime
// (expected data from scripts/gen_text_model_tests.py).

///|
let text_model : String = "all-MiniLM-L6-v2"

///|
/// Runs the model on padded rows of token ids; returns last_hidden_state
/// and the sequence length.
fn run_text_model(
  session : @runtime.Session,
  rows : Array[Array[Int32]],
) -> (@tensor.Tensor, Int32) raise {
  let mut n = 0
  for r in rows {
    if r.length() > n {
      n = r.length()
    }
  }
  let ids = []
  let mask = []
  for r in rows {
    for t in 0..<n {
      ids.push(if t < r.length() { r[t].to_int64() } else { 0L })
      mask.push(if t < r.length() { 1L } else { 0L })
    }
  }
  let shape = [rows.length(), n]
  let out = session.run([
    ("input_ids", @tensor.Tensor::i64(shape, ids)),
    ("attention_mask", @tensor.Tensor::i64(shape, mask)),
    (
      "token_type_ids",
      @tensor.Tensor::i64(shape, Array::make(ids.length(), 0L)),
    ),
  ])
  (out[0].1, n)
}

///|
/// Largest error against `expected`, failing on anything outside the
/// model-test tolerance.
fn compare_f32(
  got : FixedArray[Float],
  expected : FixedArray[Float],
  what : String,
) -> Double raise {
  assert_eq(got.length(), expected.length(), msg=what)
  let mut worst = 0.0
  for i in 0..<got.length() {
    let d = (got[i].to_double() - expected[i].to_double()).abs()
    let lim = atol + rtol * expected[i].to_double().abs()
    assert_true(d <= lim, msg="\{what}[\{i}]: \{got[i]} vs \{expected[i]}")
    if d > worst {
      worst = d
    }
  }
  worst
}

///|
/// Corpus indices by decreasing cosine similarity to `query` (stable).
fn rank(
  query : FixedArray[Float],
  corpus : Array[FixedArray[Float]],
) -> Array[Int32] {
  let sims = corpus.map(fn(c) { @text.cosine_similarity(query, c) })
  let order = Array::makei(corpus.length(), fn(i) { i })
  // insertion sort: stable, and the corpus is small
  for i in 1..<order.length() {
    let cur = order[i]
    let mut j = i - 1
    while j >= 0 && sims[order[j]] < sims[cur] {
      order[j + 1] = order[j]
      j -= 1
    }
    order[j + 1] = cur
  }
  order
}

///|
test "all-MiniLM-L6-v2 matches onnxruntime" {
  let path = model_file(text_model)
  if !@fileio.file_exists(path) {
    println(
      "SKIPPED \{text_model}: \{path} not found (run scripts/fetch_models.py)",
    )
    return
  }
  let session = @runtime.Session::from_bytes(@fileio.read_file(path))
  let wp = @text.WordPiece::from_vocab(
    @utf8.decode(@fileio.read_file("testdata/text/vocab.txt")[:]),
  )
  let base = "testdata/expected/\{text_model}"
  let load = fn(name : String) raise {
    @tensor.from_proto_bytes(@fileio.read_file("\{base}/\{name}.pb")[:]).to_f32_array()
  }
  let expected_emb = load("embeddings")
  let dim = 384
  let mut worst_hidden = 0.0
  let mut worst_emb = 0.0
  let ours = []
  for i, s in text_sentences {
    // our tokenizer must give exactly the ids onnxruntime received
    let ids = wp.encode(s).ids
    assert_eq(ids, text_token_ids[i], msg="token ids of \{s}")
    let (hidden, n) = run_text_model(session, [ids])
    let h = hidden.to_f32_array()
    if i < text_hidden_cases {
      let e = compare_f32(h, load("hidden_\{i}"), "hidden_\{i}")
      if e > worst_hidden {
        worst_hidden = e
      }
    }
    let emb = @text.l2_normalize(
      @text.mean_pool(h, 0, n, dim, Array::make(n, 1)),
    )
    let want = FixedArray::makei(dim, fn(d) { expected_emb[i * dim + d] })
    let e = compare_f32(emb, want, "embedding of \{s}")
    if e > worst_emb {
      worst_emb = e
    }
    ours.push(emb)
  }
  // a padded batch: padding must not change the embeddings
  let rows = text_token_ids[:text_batch_size].to_owned()
  let (hidden, n) = run_text_model(session, rows)
  let h = hidden.to_f32_array()
  let batch_emb = load("batch_embeddings")
  for b, r in rows {
    let mask = Array::makei(n, fn(t) { if t < r.length() { 1 } else { 0 } })
    let emb = @text.l2_normalize(@text.mean_pool(h, b * n * dim, n, dim, mask))
    let want = FixedArray::makei(dim, fn(d) { batch_emb[b * dim + d] })
    ignore(compare_f32(emb, want, "batch embedding \{b}"))
  }
  // cosine rankings: identical orders from our and onnxruntime's embeddings
  let corpus_ours = ours[:text_corpus_size].to_owned()
  let corpus_ort = Array::makei(text_corpus_size, fn(i) {
    FixedArray::makei(dim, fn(d) { expected_emb[i * dim + d] })
  })
  let queries = text_sentences.length() - text_corpus_size
  for q in 0..<queries {
    let qi = text_corpus_size + q
    let want = FixedArray::makei(dim, fn(d) { expected_emb[qi * dim + d] })
    assert_eq(
      rank(ours[qi], corpus_ours),
      rank(want, corpus_ort),
      msg="ranking for \{text_sentences[qi]}",
    )
  }
  println(
    "TEXT-MODEL \{text_model}: \{text_sentences.length()} sentences, max abs error hidden \{worst_hidden}, embedding \{worst_emb}; \{queries}/\{queries} rankings identical",
  )
}
