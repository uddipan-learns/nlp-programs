"""
Question 6 — Text Preprocessing Pipeline
=========================================
(a) Multi-stage pipeline: lowercase -> URL -> punctuation -> digits ->
    tokenize -> stopword removal. Display output after EACH stage.
(b) Lemmatize cleaned tokens; compute Token Ratio and Lexical Density.
(c) Wrap everything in a reusable clean_text(text) -> list[str] function.
"""

import re
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

raw_text = ("The Government of India, on 15th August 2025, announced ₹500 Cr "
            "funding!!! Visit https://india.gov.in for details… "
            "#Independence @PMOIndia.")

# Pre-compute reusable objects (don't build these inside a loop — they're expensive).
STOP = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

# =============================================================================
# (a) Stage-by-stage pipeline (visible intermediate outputs)
# =============================================================================
print("=" * 70)
print("(a) Preprocessing — stage-by-stage output")
print("=" * 70)
print(f"\nORIGINAL:\n  {raw_text}")

# Stage 1: lowercase — standardises case so "Government" == "government".
stage1 = raw_text.lower()
print(f"\nStage 1 (lowercase):\n  {stage1}")

# Stage 2: remove URLs — regex matches http:// or https:// followed by
# any non-whitespace characters.
stage2 = re.sub(r"https?://\S+", "", stage1)
print(f"\nStage 2 (URL removed):\n  {stage2}")

# Stage 3: remove punctuation & special symbols. [^\w\s] means:
# NOT a word-character AND NOT whitespace -> matches ! @ # ₹ … etc.
stage3 = re.sub(r"[^\w\s]", " ", stage2)
print(f"\nStage 3 (punctuation removed):\n  {stage3}")

# Stage 4: remove digits (both standalone and embedded within tokens).
stage4 = re.sub(r"\d+", "", stage3)
print(f"\nStage 4 (digits removed):\n  {stage4}")

# Stage 5: tokenize — split cleaned string into words.
stage5 = word_tokenize(stage4)
print(f"\nStage 5 (tokenized):\n  {stage5}")

# Stage 6: remove stopwords. Also drop any empty/whitespace artifacts.
stage6 = [tok for tok in stage5 if tok not in STOP and tok.strip()]
print(f"\nStage 6 (stopwords removed):\n  {stage6}")

cleaned_tokens = stage6

# =============================================================================
# (b) Lemmatization + Token Ratio + Lexical Density
# =============================================================================
print("\n" + "=" * 70)
print("(b) Lemmatize + compute Token Ratio and Lexical Density")
print("=" * 70)

# Lemmatize each token. Default POS is 'n' (noun); for richer output you could
# first POS-tag and map to WordNet POS, but for this short input 'n' is fine.
lemmas = [LEMMATIZER.lemmatize(tok) for tok in cleaned_tokens]
print(f"\nLemmatized tokens:\n  {lemmas}")

# ---- Token (Type) Ratio = |unique types| / |total tokens| ----
types = set(lemmas)
token_ratio = len(types) / len(lemmas) if lemmas else 0

# ---- Lexical Density = content_words / total_tokens * 100 ----
# Tag the cleaned tokens and count content words (N, V, J, R).
pos_tagged = nltk.pos_tag(lemmas)
content_prefixes = ('NN', 'VB', 'JJ', 'RB')
content_words = [w for w, t in pos_tagged if t.startswith(content_prefixes)]
lex_density = len(content_words) / len(lemmas) * 100 if lemmas else 0

print(f"\nToken Ratio      : {len(types)}/{len(lemmas)} = {token_ratio:.4f}")
print(f"Lexical Density  : {len(content_words)}/{len(lemmas)} = {lex_density:.2f}%")
print("\nHigh Token Ratio here is expected because the input is short —")
print("almost every surviving token after cleaning is unique.")

# =============================================================================
# (c) Reusable clean_text() function
# =============================================================================
print("\n" + "=" * 70)
print("(c) clean_text(text) — reusable function")
print("=" * 70)

def clean_text(text: str) -> list[str]:
    """
    End-to-end cleaning pipeline.
      1. Lowercase.
      2. Remove URLs.
      3. Remove punctuation / special symbols.
      4. Remove digits.
      5. Tokenize.
      6. Remove stopwords.
      7. Lemmatize surviving tokens.
    Returns a list of cleaned lemmas.
    """
    text = text.lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", "", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP and t.strip()]
    lemmas = [LEMMATIZER.lemmatize(t) for t in tokens]
    return lemmas

# Demo on three new sentences
demos = [
    "Check out OpenAI's latest release at https://openai.com — released on 02-Feb-2024!",
    "The 5G rollout in Mumbai covers 1000+ towers #Telecom @Jio",
    "ChatGPT & Claude are transforming AI workflows across 50 industries!!!",
]
for i, d in enumerate(demos, 1):
    print(f"\nDemo {i}:")
    print(f"  INPUT : {d}")
    print(f"  OUTPUT: {clean_text(d)}")
