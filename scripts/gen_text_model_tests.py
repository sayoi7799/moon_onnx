"""Generate the whole-model test data for all-MiniLM-L6-v2 (sentence
embeddings): expected outputs from onnxruntime.

Corpus: web/sentences.txt (40 sentences written for this project, also
used by the browser demo). Queries: QUERIES below.

For every sentence and query, tokenized with Hugging Face tokenizers 0.23.3
and the model's tokenizer.json (no padding, truncation 256):
* the token ids (the MoonBit test checks its own tokenizer gives the same);
* the sentence embedding: mean of last_hidden_state over the tokens, then
  L2-normalized (sentence-transformers' Pooling(mean) + Normalize), from
  onnxruntime 1.31.1 run one sentence at a time.
Also:
* last_hidden_state itself for the first HIDDEN_CASES sentences;
* embeddings of the first BATCH sentences run as one padded batch
  (attention_mask 0 on padding), which exercises the mask path;
* the rankings themselves are not stored: the MoonBit test ranks the corpus
  for every query twice with the same code, from these embeddings and from
  its own, and requires identical orders. The script prints the smallest
  gap between neighbouring cosines for reference.

onnxruntime: CPUExecutionProvider, one thread, graph optimizations disabled.

Needs .cache/models/all-MiniLM-L6-v2.onnx and -tokenizer.json
(scripts/fetch_models.py).
Outputs: testdata/expected/all-MiniLM-L6-v2/*.pb, tests/models/text_manifest_wbtest.mbt.
Run: .cache/venv/Scripts/python scripts/gen_text_model_tests.py
"""

import os
import sys

import numpy as np
import onnxruntime as ort
import tokenizers
from onnx import numpy_helper
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, ROOT, mbt_string, write_generated  # noqa: E402

MODEL = "all-MiniLM-L6-v2"
QUERIES = [
    "Someone is making music.",
    "What will the weather be like tomorrow?",
    "Animals in the backyard",
    "How do I cook a healthy dinner?",
    "Sports competition results",
    "Software bugs and debugging",
    "Money and the economy",
    "Travelling by plane or train",
    "Natural disasters",
    "Studying at school",
]
HIDDEN_CASES = 4
BATCH = 6


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def run(sess, ids_rows):
    """Padded batch run; returns (last_hidden_state, mask)."""
    n = max(len(r) for r in ids_rows)
    ids = np.zeros((len(ids_rows), n), np.int64)
    mask = np.zeros((len(ids_rows), n), np.int64)
    for i, r in enumerate(ids_rows):
        ids[i, : len(r)] = r
        mask[i, : len(r)] = 1
    out = sess.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})
    return out[0], mask


def embed(hidden, mask):
    """sentence-transformers mean pooling + L2 normalization, in float32."""
    m = mask[..., None].astype(np.float32)
    summed = (hidden * m).sum(axis=1)
    counts = np.clip(m.sum(axis=1), 1e-9, None)
    e = summed / counts
    return (e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def save_pb(arr, rel):
    path = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(numpy_helper.from_array(np.ascontiguousarray(arr)).SerializeToString())


def main():
    if tokenizers.__version__ != "0.23.3":
        sys.exit("tokenizers 0.23.3 required")
    with open(os.path.join(ROOT, "web", "sentences.txt"), encoding="utf-8") as f:
        corpus = [line.strip() for line in f if line.strip()]
    tok = Tokenizer.from_file(os.path.join(CACHE, "models", f"{MODEL}-tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(256)
    sess = session(os.path.join(CACHE, "models", f"{MODEL}.onnx"))
    texts = corpus + QUERIES
    ids = [tok.encode(t).ids for t in texts]

    base = f"testdata/expected/{MODEL}"
    embs = []
    for i, r in enumerate(ids):
        h, m = run(sess, [r])
        if i < HIDDEN_CASES:
            save_pb(h, f"{base}/hidden_{i}.pb")
        embs.append(embed(h, m)[0])
    embs = np.stack(embs)
    save_pb(embs, f"{base}/embeddings.pb")
    hb, mb = run(sess, ids[:BATCH])
    batch = embed(hb, mb)
    save_pb(batch, f"{base}/batch_embeddings.pb")
    print("batch vs single max diff:", float(np.abs(batch - embs[:BATCH]).max()))

    c = embs[: len(corpus)]
    q = embs[len(corpus) :]
    sims = q @ c.T
    rankings = [list(map(int, np.argsort(-s, kind="stable"))) for s in sims]
    gaps = [float(np.min(-np.diff(np.sort(s)[::-1]))) for s in sims]
    print("smallest gap between neighbouring cosines:", min(gaps))
    for qi, r in enumerate(rankings):
        print(f"  {QUERIES[qi]!r}: {corpus[r[0]]!r} ({sims[qi][r[0]]:.3f})")

    body = [
        "///|\n/// Corpus (web/sentences.txt) followed by the queries.\n",
        f"let text_corpus_size : Int = {len(corpus)}\n\n",
        "///|\nlet text_sentences : Array[String] = [\n",
        "".join(f"  {mbt_string(t)},\n" for t in texts),
        "]\n\n",
        "///|\n/// Token ids from Hugging Face tokenizers (one row per sentence).\n",
        "let text_token_ids : Array[Array[Int]] = [\n",
        "".join(f"  {r},\n" for r in ids),
        "]\n\n",
        f"///|\nlet text_hidden_cases : Int = {HIDDEN_CASES}\n\n",
        f"///|\nlet text_batch_size : Int = {BATCH}\n",
    ]
    write_generated(
        os.path.join(ROOT, "tests", "models", "text_manifest_wbtest.mbt"),
        "scripts/gen_text_model_tests.py",
        "onnxruntime 1.31.1 and tokenizers 0.23.3 on all-MiniLM-L6-v2; sentences written for this project",
        ".cache/venv/Scripts/python scripts/gen_text_model_tests.py",
        "".join(body),
    )


if __name__ == "__main__":
    main()
