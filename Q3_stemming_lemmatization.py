"""
Question 3 — Stemming and Lemmatization
========================================
(a) Apply Porter, Lancaster, Snowball stemmers to a list of words.
(b) Apply WordNet lemmatizer with proper POS tags and compare.
(c) Short comparative analysis: when to prefer stemming vs lemmatization.
"""

import nltk
import pandas as pd

nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer, WordNetLemmatizer

# Test words — chosen to expose differences between stemmers and lemmatizers.
# "better" (adj comparative), "geese" (irregular plural), "flies" (verb/noun).
words = ["running", "flies", "better", "studies", "geese", "easily", "caring", "leaves"]

# =============================================================================
# (a) Apply 3 stemmers and build a comparison DataFrame
# =============================================================================
print("=" * 70)
print("(a) Stemming with Porter, Lancaster, Snowball")
print("=" * 70)

# Porter: classic, moderate aggressiveness. Widely used baseline.
porter = PorterStemmer()
# Lancaster: most aggressive — often produces very short, sometimes over-stemmed roots.
lancaster = LancasterStemmer()
# Snowball (aka Porter2): improved Porter — better rule handling, supports many languages.
snowball = SnowballStemmer('english')

stem_df = pd.DataFrame({
    "Word":      words,
    "Porter":    [porter.stem(w) for w in words],
    "Lancaster": [lancaster.stem(w) for w in words],
    "Snowball":  [snowball.stem(w) for w in words],
})

print("\nStemmer comparison:")
print(stem_df.to_string(index=False))

# =============================================================================
# (b) Lemmatize with WordNet, using the correct POS tag for each word
# =============================================================================
print("\n" + "=" * 70)
print("(b) WordNet Lemmatization (POS-aware)")
print("=" * 70)

# WordNet POS tags: 'n' = noun, 'v' = verb, 'a' = adjective, 'r' = adverb
# Without POS, WordNetLemmatizer defaults to 'n' and often fails to lemmatize verbs.
word_pos = {
    "running": "v", "flies": "v",   "better": "a", "studies": "v",
    "geese":   "n", "easily": "r",  "caring": "v", "leaves":  "v",
}

lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(w, pos=word_pos[w]) for w in words]

compare_df = pd.DataFrame({
    "Word":      words,
    "POS":       [word_pos[w] for w in words],
    "Porter":    stem_df["Porter"],
    "Lancaster": stem_df["Lancaster"],
    "Snowball":  stem_df["Snowball"],
    "Lemma":     lemmas,
})

print("\nFull comparison (Stemming vs Lemmatization):")
print(compare_df.to_string(index=False))

# =============================================================================
# (c) Comparative analysis
# =============================================================================
print("\n" + "=" * 70)
print("(c) Analysis: When to prefer Stemming vs Lemmatization")
print("=" * 70)

analysis = """
1. Stemming is a crude, rule-based chopping of suffixes. It is FAST and does
   NOT need a dictionary — ideal for large-scale tasks like search indexing
   and information retrieval where speed matters more than correctness.
   Example: Lancaster reduced 'easily' -> 'easy' and 'caring' -> 'car' (wrong!).

2. Lemmatization uses a dictionary (WordNet) and POS info to return a VALID
   base word (lemma). It is slower but linguistically correct.
   Example: 'geese' -> 'goose', 'better' -> 'good', 'flies' -> 'fly'.
   Stemmers cannot handle these irregulars at all.

3. Prefer STEMMING for: search engines, large-scale IR, simple keyword
   matching, or when downstream models can tolerate noisy roots.

4. Prefer LEMMATIZATION for: chatbots, question answering, semantic
   analysis, machine translation — anywhere meaning and grammatical
   correctness matter.
"""
print(analysis)
