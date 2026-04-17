"""
Question 7 — N-Gram Language Modelling
=======================================
(a) Unigrams, bigrams, trigrams on a short sentence.
(b) Bigram frequency distribution on first 500 words of Emma corpus.
(c) Predict the most likely word after 'she' using ConditionalFreqDist.
"""

import nltk

nltk.download('gutenberg', quiet=True)
nltk.download('punkt', quiet=True)

from nltk.util import ngrams
from nltk.probability import FreqDist, ConditionalFreqDist
from nltk.corpus import gutenberg

# =============================================================================
# (a) Unigrams, bigrams, trigrams from a sentence
# =============================================================================
print("=" * 70)
print("(a) Unigrams, Bigrams, Trigrams")
print("=" * 70)

sentence = "You shall know a word by the company it keeps."

# Basic whitespace split — for tiny demos this is enough (no punctuation handling needed).
tokens = sentence.split()

# ngrams(seq, n) returns an iterator of n-sized sliding-window tuples.
# Example for n=2: (w0,w1), (w1,w2), (w2,w3), ...
for n, label in [(1, "Unigrams"), (2, "Bigrams"), (3, "Trigrams")]:
    print(f"\n{label} (n={n}):")
    for g in ngrams(tokens, n):
        print(f"  {g}")

# =============================================================================
# (b) Bigram frequency distribution on first 500 tokens of Emma
# =============================================================================
print("\n" + "=" * 70)
print("(b) Top-10 Bigrams in first 500 tokens of austen-emma")
print("=" * 70)

# Pull the first 500 tokens from the Emma corpus. We lowercase them to merge
# "The"/"the" variants and get a cleaner frequency count.
emma_words = [w.lower() for w in gutenberg.words('austen-emma.txt')[:500]]

# Generate bigrams and feed them into FreqDist (which is a Counter subclass).
bigrams_list = list(ngrams(emma_words, 2))
bigram_fd = FreqDist(bigrams_list)

print("\nTop 10 most common bigrams:")
for bg, count in bigram_fd.most_common(10):
    # bg is a tuple like ('the', 'cat'); convert to str for padded printing
    print(f"  {str(bg):<30} -> {count}")

# =============================================================================
# (c) Next-word prediction with ConditionalFreqDist
# =============================================================================
print("\n" + "=" * 70)
print("(c) Predict the next word after 'she'")
print("=" * 70)

# Use a larger slice to get more statistical signal for common words like "she".
emma_large = [w.lower() for w in gutenberg.words('austen-emma.txt')[:20000]]
bigrams_large = list(ngrams(emma_large, 2))

# ConditionalFreqDist: for each condition (here: the FIRST word of a bigram),
# stores a FreqDist of the SECOND words. Mental model:
#   cfd['she']['was']  -> count of "she was"
#   cfd['she']['had']  -> count of "she had"
cfd = ConditionalFreqDist(bigrams_large)

# Get the top 5 words that most commonly follow "she".
top_candidates = cfd['she'].most_common(5)
print("\nTop 5 words following 'she':")
for word, count in top_candidates:
    print(f"  she {word:<10} -> {count}")

# The #1 prediction is the most likely next word based on empirical frequency.
most_likely = top_candidates[0][0] if top_candidates else "(none)"
print(f"\nPrediction: the word most likely to follow 'she' is -> '{most_likely}'")

print("""
Probabilistic reasoning:
  P(w_next | w_prev = 'she')  =  count('she', w_next) / count('she', *)

  A bigram model assumes the next word depends only on the immediately
  previous word (Markov assumption of order 1). We estimate the conditional
  probability from observed frequencies in the training corpus. The word
  with the highest count is the MLE (Maximum Likelihood Estimate) next word.
""")
