"""
Question 1 — Corpus Exploration & Lexical Statistics
=====================================================
Using the NLTK Gutenberg corpus (austen-emma.txt):
  (a) Load text, show first 100 tokens, total tokens, unique types.
  (b) Compute Type-Token Ratio (TTR) and Lexical Density.
  (c) Plot top-20 most frequent tokens AFTER removing stopwords & punctuation.
"""

import string
import nltk
import matplotlib
matplotlib.use('Agg')  # non-interactive backend (no GUI popup)
import matplotlib.pyplot as plt

# --- One-time downloads (safe to re-run; NLTK skips if already present) ---
nltk.download('gutenberg', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('punkt', quiet=True)

from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist

# =============================================================================
# (a) Load the text & basic statistics
# =============================================================================
print("=" * 70)
print("(a) Corpus Loading & Basic Statistics")
print("=" * 70)

# gutenberg.words() returns a list of tokenized words (punctuation included)
emma_tokens = gutenberg.words('austen-emma.txt')

# Print the first 100 tokens for a quick preview of the data
print("\nFirst 100 tokens:")
print(emma_tokens[:100])

# Total tokens = size of the running text (each word occurrence counts)
total_tokens = len(emma_tokens)

# Unique "types" = distinct vocabulary (case-insensitive to avoid "The" vs "the")
unique_types = set(token.lower() for token in emma_tokens)
total_types = len(unique_types)

print(f"\nTotal tokens (running words): {total_tokens}")
print(f"Total unique types (vocabulary): {total_types}")

# =============================================================================
# (b) Type-Token Ratio (TTR) & Lexical Density
# =============================================================================
print("\n" + "=" * 70)
print("(b) Type-Token Ratio (TTR) & Lexical Density")
print("=" * 70)

# ---- Type-Token Ratio ----
# Formula: TTR = (Number of unique types) / (Total number of tokens)
# Range: 0 to 1. Higher TTR => richer / more varied vocabulary.
ttr = total_types / total_tokens
print(f"\nFormula: TTR = |Types| / |Tokens|")
print(f"TTR = {total_types} / {total_tokens} = {ttr:.4f}")

# ---- Lexical Density ----
# Formula: LD = (Number of CONTENT words) / (Total tokens) * 100
# Content words = Nouns, Verbs, Adjectives, Adverbs (carry meaning).
# Function words = pronouns, determiners, conjunctions, prepositions (grammar glue).
# POS-tagging the whole corpus is expensive, so we sample 10,000 tokens.
sample = emma_tokens[:10000]
pos_tags = nltk.pos_tag(sample)

# POS tags starting with these prefixes are content words in the Penn Treebank tagset
content_prefixes = ('NN', 'VB', 'JJ', 'RB')  # Noun, Verb, Adjective, Adverb
content_words = [w for w, t in pos_tags if t.startswith(content_prefixes)]

lexical_density = (len(content_words) / len(sample)) * 100
print(f"\nFormula: Lexical Density = (Content Words / Total Tokens) x 100")
print(f"Lexical Density (on 10k sample) = {lexical_density:.2f}%")

# ---- Interpretation ----
print("\nInterpretation:")
print(f"  - TTR of ~{ttr:.3f} is LOW, which is expected for a long novel:")
print("    as text grows, new unique words appear less often (Heaps' Law).")
print(f"  - Lexical Density of ~{lexical_density:.1f}% indicates a moderate")
print("    proportion of content-bearing words — typical for literary prose.")

# =============================================================================
# (c) Top-20 frequency plot AFTER removing stopwords & punctuation
# =============================================================================
print("\n" + "=" * 70)
print("(c) Top-20 Most Frequent Tokens (cleaned)")
print("=" * 70)

# Build a set of stopwords for O(1) lookup during filtering
stop_set = set(stopwords.words('english'))
punct_set = set(string.punctuation)

# Clean the corpus:
#   1. Lowercase everything (so "The" and "the" collapse to one type)
#   2. Remove stopwords (a, the, of, ...)
#   3. Remove punctuation tokens (. , ; ! ? ...)
#   4. Keep only purely alphabetic tokens (drops numbers, symbols)
cleaned_tokens = [
    t.lower() for t in emma_tokens
    if t.lower() not in stop_set
    and t not in punct_set
    and t.isalpha()
]

# FreqDist is NLTK's frequency counter (like collections.Counter)
freq_dist = FreqDist(cleaned_tokens)
top_20 = freq_dist.most_common(20)

print("\nTop 20 tokens after cleaning:")
for word, count in top_20:
    print(f"  {word:<15} {count}")

# ---- Visualization ----
words, counts = zip(*top_20)
plt.figure(figsize=(12, 6))
plt.bar(words, counts, color='steelblue')
plt.xticks(rotation=45, ha='right')
plt.title("Top 20 Most Frequent Tokens in Emma (Stopwords & Punctuation Removed)")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig('q1_top20_frequency.png', dpi=100)
print("\nPlot saved to: q1_top20_frequency.png")

print("\nObservation:")
print("  Before cleaning, the top tokens were dominated by function words")
print("  like 'the', 'to', 'and'. After removing stopwords, we see content")
print("  words like character names ('Emma', 'Harriet') and domain-relevant")
print("  words surface — giving a much better sense of what the text is about.")
