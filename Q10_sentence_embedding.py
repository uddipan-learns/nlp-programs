"""
Question 10 — Sentence Embedding & Semantic Similarity
=======================================================
(a) Encode five sentences with SBERT (bert-base-nli-mean-tokens).
(b) Cosine similarity between a query and each sentence; rank results.
(c) Interpretation + one limitation + one improvement.
"""

import numpy as np

# =============================================================================
# Dependencies:
#   pip install sentence-transformers
# =============================================================================
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise SystemExit(
        "sentence-transformers is not installed.\n"
        "Install with: pip install sentence-transformers"
    )

# =============================================================================
# (a) Encode five sentences
# =============================================================================
print("=" * 70)
print("(a) Encode sentences with SBERT")
print("=" * 70)

# bert-base-nli-mean-tokens: a Sentence-BERT model fine-tuned on NLI data.
# It produces a 768-dimensional embedding per sentence using mean-pooling over
# BERT's token outputs. It's legacy but matches the reference notebook.
model = SentenceTransformer('bert-base-nli-mean-tokens')

sentences = [
    "James Hutton is often viewed as the first modern geologist.",
    "In 1785 he presented a paper titled Theory of the Earth.",
    "Hutton proposed that the Earth was perpetually being formed.",
    "Machine learning is transforming healthcare.",
    "Deep learning models require huge datasets.",
]

# model.encode(list_of_str) returns an ndarray of shape (n_sentences, dim).
embeddings = model.encode(sentences)
print(f"\nEmbedding matrix shape: {embeddings.shape}")
print(f"Each sentence -> {embeddings.shape[1]}-dimensional dense vector.")

# =============================================================================
# (b) Cosine similarity ranking
# =============================================================================
print("\n" + "=" * 70)
print("(b) Cosine similarity ranking")
print("=" * 70)

def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """
    Cosine similarity = dot(u, v) / (||u|| * ||v||).
    Output range: [-1, 1]. In practice with sentence embeddings, close to 1
    means "similar meaning", close to 0 means "unrelated".
    """
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))

query = "Who is known as the father of modern geology?"
query_vec = model.encode([query])[0]  # shape: (dim,)

# Compute similarity between the query and every candidate sentence.
scores = [(sent, cosine(query_vec, emb)) for sent, emb in zip(sentences, embeddings)]

# Sort in descending order of similarity — highest score first.
scores.sort(key=lambda x: x[1], reverse=True)

print(f"\nQuery: {query}\n")
print("Ranked by cosine similarity:")
for rank, (sent, score) in enumerate(scores, 1):
    print(f"  {rank}. [{score:.4f}] {sent}")

# =============================================================================
# (c) Interpretation, limitation, and proposed improvement
# =============================================================================
print("\n" + "=" * 70)
print("(c) Interpretation & Discussion")
print("=" * 70)

top_sent, top_score = scores[0]
print(f"""
Interpretation
--------------
Top-ranked sentence: "{top_sent}"  (score = {top_score:.4f})

The first two sentences about James Hutton are expected to rank highest
because they share strong semantic overlap with the query's intent —
"father of modern geology" maps closely to "first modern geologist".
The last two sentences about Machine Learning and Deep Learning should
rank lowest because their topics are entirely unrelated.

Notice: the query does NOT contain the literal strings "Hutton" or
"geologist", yet the top match surfaces them — this is the power of
dense semantic embeddings over keyword-based search (e.g., TF-IDF).

Limitation of sentence-level cosine similarity
----------------------------------------------
Mean-pooled sentence embeddings lose fine-grained information. Two
sentences can have high cosine similarity despite differing in key
facts (entities, dates, negations). For example, "Hutton was born in
1726" and "Hutton died in 1726" would still rank very similarly,
because most tokens overlap.

Proposed improvement
--------------------
Use a two-stage retrieve-and-rerank pipeline:
  1. RETRIEVE: use SBERT (dense) to fetch the top-K candidates quickly
     from a large corpus (good recall, cheap).
  2. RERANK : pass (query, candidate) pairs through a CROSS-ENCODER
     (e.g., ms-marco-MiniLM-L-12-v2) for a precise semantic score.
Cross-encoders attend to both sentences simultaneously and handle
negation and entity mismatches far better than bi-encoders like SBERT.

Additional improvements: hybrid search (dense + BM25), fine-tuning on
domain-specific query-document pairs, or use of larger modern models
like 'all-mpnet-base-v2' instead of 'bert-base-nli-mean-tokens'.
""")
