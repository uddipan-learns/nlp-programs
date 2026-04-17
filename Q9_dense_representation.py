"""
Question 9 — Dense Representations: SVD/LSA & Word2Vec
=======================================================
(a) TruncatedSVD on a term-document matrix for dimensionality reduction.
(b) Train Word2Vec Skip-gram on toy sentences; inspect vector + similar words.
(c) CBoW vs Skip-gram — contrast with observations.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD

# =============================================================================
# (a) TruncatedSVD on a count matrix
# =============================================================================
print("=" * 70)
print("(a) TruncatedSVD for Latent Semantic Analysis")
print("=" * 70)

docs = [
    "NLP is a field of Computer Science and Linguistics",
    "NLP is fun",
    "NLP makes humans and computers interact",
]

# 1. Build the term-document count matrix.
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(docs)     # shape: (n_docs, n_vocab)
print(f"\nOriginal term-document matrix shape: {X.shape}")

# 2. TruncatedSVD reduces the high-dim sparse matrix to a dense low-dim one.
#    With n_components=2 we can plot docs or compute cheap similarities.
#    TruncatedSVD on a TF/TF-IDF matrix is the basis of Latent Semantic Analysis (LSA).
svd = TruncatedSVD(n_components=2, random_state=42)
X_reduced = svd.fit_transform(X)

reduced_df = pd.DataFrame(
    X_reduced,
    columns=["Component 1", "Component 2"],
    index=[f"Doc{i+1}" for i in range(len(docs))],
)
print("\n2-D document representation:")
print(reduced_df.round(4))

# explained_variance_ratio_ tells us how much information each component preserves.
print(f"\nExplained variance ratio per component: {svd.explained_variance_ratio_}")
print(f"Total variance captured: {svd.explained_variance_ratio_.sum():.4f}")

print("""
Insight: Docs with overlapping vocabulary land close together in 2-D space.
Even though Doc1 and Doc3 differ word-by-word, they share 'and' and are both
longer, so they tend to land closer than the short Doc2 ('NLP is fun').
""")

# =============================================================================
# (b) Word2Vec Skip-gram training with gensim
# =============================================================================
print("=" * 70)
print("(b) Word2Vec Skip-gram")
print("=" * 70)

try:
    from gensim.models import Word2Vec

    sentences = [
        ["i", "love", "nlp"],
        ["i", "love", "ai"],
        ["nlp", "is", "interesting"],
        ["ai", "is", "powerful"],
    ]

    # Key Word2Vec hyperparameters:
    #   vector_size : dimensionality of each word vector
    #   window      : maximum distance between current and predicted word
    #   min_count   : ignore words with total frequency less than this
    #   sg=1        : Skip-gram (sg=0 -> CBoW)
    #   epochs      : number of passes over the corpus
    model = Word2Vec(
        sentences=sentences,
        vector_size=50,
        window=2,
        min_count=1,
        sg=1,              # Skip-gram
        epochs=100,
        seed=42,
    )

    # Inspect the 50-dim embedding for "nlp".
    nlp_vec = model.wv["nlp"]
    print(f"\nVector for 'nlp' (first 10 dims): {nlp_vec[:10]}")
    print(f"Vector shape: {nlp_vec.shape}")

    # model.wv.most_similar(word, topn) returns top-N nearest neighbors
    # by cosine similarity in the learned vector space.
    print("\nTop-3 words most similar to 'nlp':")
    for word, sim in model.wv.most_similar("nlp", topn=3):
        print(f"  {word:<12} similarity = {sim:.4f}")

    print("""
Observations:
  - With only 4 tiny sentences, the learned vectors are not meaningful
    semantically — they just reflect local co-occurrence in this micro-corpus.
  - In a real corpus (millions of tokens), 'nlp' would cluster near words
    like 'language', 'text', 'linguistics', 'transformer', etc.
""")
except ImportError:
    print("\n[Install required] Run: pip install gensim")

# =============================================================================
# (c) CBoW vs Skip-gram — conceptual contrast
# =============================================================================
print("=" * 70)
print("(c) CBoW vs Skip-gram")
print("=" * 70)

print("""
CBoW (Continuous Bag of Words)
  - Objective : predict the TARGET word given its surrounding CONTEXT.
              e.g. context = ['I','love','___','a','lot'] -> predict 'you'
  - Training  : Faster; averages context vectors.
  - Data need : Works well with SMALL to medium corpora.
  - Rare words: Poor — frequent words dominate training signal.

Skip-gram
  - Objective : predict the CONTEXT words given the TARGET word.
              e.g. target = 'you' -> predict ['I','love','a','lot']
  - Training  : Slower (more (target, context) pairs per sentence).
  - Data need : Thrives on LARGE corpora with many unique words.
  - Rare words: Good — each occurrence generates multiple training pairs,
                so rare words still receive enough gradient updates.

Rule of thumb:
  - Use CBoW for small, clean corpora and faster training.
  - Use Skip-gram for large, diverse corpora with many infrequent terms.
  - Negative sampling + Skip-gram is the de-facto choice for high-dim
    embeddings in modern NLP pipelines.
""")
