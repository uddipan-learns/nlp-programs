"""
Question 8 — Sparse Text Representation (BoW, Count, TF-IDF)
=============================================================
(a) CountVectorizer document-term matrix (pandas DataFrame).
(b) Effect of min_df / max_df on vocabulary.
(c) TfidfVectorizer matrix; identify token with highest TF-IDF weight.
"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Small toy corpus. "NLP" and "is" appear in multiple docs (candidates for pruning).
docs = [
    "NLP is a field of Computer Science and Linguistics",
    "NLP is fun",
    "NLP makes humans and computers interact",
]

# =============================================================================
# (a) Basic CountVectorizer -> document-term matrix
# =============================================================================
print("=" * 70)
print("(a) CountVectorizer Document-Term Matrix")
print("=" * 70)

# CountVectorizer converts a collection of text documents into a sparse matrix
# of token counts. By default it:
#   - lowercases input
#   - tokenises on word boundaries
#   - drops single-character tokens (so "a" is removed!)
vectorizer = CountVectorizer()
dtm = vectorizer.fit_transform(docs)

# .toarray() densifies the sparse matrix; useful for small demos, avoid at scale.
count_df = pd.DataFrame(
    dtm.toarray(),
    columns=vectorizer.get_feature_names_out(),
    index=[f"Doc{i+1}" for i in range(len(docs))],
)
print("\nVocabulary:", vectorizer.get_feature_names_out().tolist())
print("\nDocument-Term Matrix:")
print(count_df)

# =============================================================================
# (b) min_df and max_df — vocabulary pruning
# =============================================================================
print("\n" + "=" * 70)
print("(b) Effect of min_df=2 and max_df=2")
print("=" * 70)

# min_df=2  -> keep tokens appearing in AT LEAST 2 documents
# max_df=2  -> keep tokens appearing in AT MOST 2 documents
# Intersecting both: tokens must appear in EXACTLY 2 documents.
vec_pruned = CountVectorizer(min_df=2, max_df=2)
dtm_pruned = vec_pruned.fit_transform(docs)

pruned_df = pd.DataFrame(
    dtm_pruned.toarray(),
    columns=vec_pruned.get_feature_names_out(),
    index=[f"Doc{i+1}" for i in range(len(docs))],
)
print("\nPruned vocabulary:", vec_pruned.get_feature_names_out().tolist())
print("\nPruned DTM:")
print(pruned_df)

print("""
Explanation of pruning:
  - 'nlp' and 'is' appear in ALL 3 documents, so max_df=2 rules them out.
  - Most other terms appear in only 1 document, so min_df=2 rules them out.
  - Only tokens occurring in exactly 2 documents survive both filters.
  - In practice: max_df drops noisy "stopword-like" high-frequency words,
    while min_df drops rare, sparse terms that add little signal.
""")

# =============================================================================
# (c) TF-IDF Vectorizer — identify highest-weight token
# =============================================================================
print("=" * 70)
print("(c) TF-IDF Vectorizer")
print("=" * 70)

# TF-IDF = Term Frequency x Inverse Document Frequency.
#   - TF: how often a term appears in a single document (relevance to doc).
#   - IDF: log(N / df). Rare terms across the corpus get a LARGER weight.
#   - Product: terms that are frequent in one document but rare across the
#     corpus score highest (they are distinctive to that document).
tfidf_vec = TfidfVectorizer()
tfidf_matrix = tfidf_vec.fit_transform(docs)

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vec.get_feature_names_out(),
    index=[f"Doc{i+1}" for i in range(len(docs))],
)
print("\nTF-IDF Matrix (rounded):")
print(tfidf_df.round(4))

# Stack the DataFrame into a long list of (doc, term, weight), then pick the max.
stacked = tfidf_df.stack()
max_idx = stacked.idxmax()          # (document_label, term)
max_val = stacked.max()
print(f"\nHighest TF-IDF weight: {max_val:.4f}")
print(f"  -> Document: {max_idx[0]}, Term: '{max_idx[1]}'")

print(f"""
Justification:
  The token '{max_idx[1]}' scores highest because:
    (1) It appears multiple times OR in a very short document (boosts TF).
    (2) It appears in only a single document of the corpus, maximising its
        IDF = log(N / df).
  Short documents like 'NLP is fun' cause surviving terms to get very high
  TF-IDF weights because the term frequency is a large fraction of the doc.
""")
