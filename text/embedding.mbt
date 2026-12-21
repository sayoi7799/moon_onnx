// Sentence embeddings from a BERT-style encoder output: mean pooling over
// the real (non-padding) tokens, L2 normalization and cosine similarity, as
// in sentence-transformers' Pooling(mean) + Normalize modules.

///|
/// Mean of the token vectors of one sequence, counting only positions whose
/// `mask` value is non-zero. `hidden` holds `seq_len` rows of `dim` floats
/// starting at `offset` (one sequence of a [batch, seq_len, dim] output).
/// Like sentence-transformers, the divisor is at least 1e-9.
pub fn mean_pool(
  hidden : FixedArray[Float],
  offset : Int32,
  seq_len : Int32,
  dim : Int32,
  mask : Array[Int32],
) -> FixedArray[Float] {
  let sum = FixedArray::make(dim, 0.0)
  let mut count = 0.0
  for t in 0..<seq_len {
    if t < mask.length() && mask[t] != 0 {
      count = count + 1.0
      let row = offset + t * dim
      for d in 0..<dim {
        sum[d] = sum[d] + hidden[row + d].to_double()
      }
    }
  }
  let div = if count < 1.0e-9 { 1.0e-9 } else { count }
  FixedArray::makei(dim, fn(d) { Float::from_double(sum[d] / div) })
}

///|
/// `v` divided by its Euclidean norm (at least 1e-12, as in PyTorch's
/// `F.normalize`).
pub fn l2_normalize(v : FixedArray[Float]) -> FixedArray[Float] {
  let mut ss = 0.0
  for x in v {
    ss = ss + x.to_double() * x.to_double()
  }
  let norm = ss.sqrt()
  let div = if norm < 1.0e-12 { 1.0e-12 } else { norm }
  FixedArray::makei(v.length(), fn(i) {
    Float::from_double(v[i].to_double() / div)
  })
}

///|
/// Cosine similarity of two vectors of the same length (0 if either is zero).
pub fn cosine_similarity(
  a : FixedArray[Float],
  b : FixedArray[Float],
) -> Double {
  let mut dot = 0.0
  let mut na = 0.0
  let mut nb = 0.0
  for i in 0..<a.length() {
    let x = a[i].to_double()
    let y = b[i].to_double()
    dot = dot + x * y
    na = na + x * x
    nb = nb + y * y
  }
  if na == 0.0 || nb == 0.0 {
    0.0
  } else {
    dot / (na.sqrt() * nb.sqrt())
  }
}
