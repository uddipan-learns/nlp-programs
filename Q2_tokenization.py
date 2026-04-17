"""
Question 2 — Tokenization Techniques
=====================================
(a) Word / Sentence / Tweet tokenizers on a tricky paragraph.
(b) Custom regex tokenizer preserving contractions, separating punctuation.
(c) Subword tokenization with Hugging Face BERT (uncased) and GPT-2.
"""

import re
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.tokenize import word_tokenize, sent_tokenize, TweetTokenizer

# =============================================================================
# (a) Compare three NLTK tokenizers on the same paragraph
# =============================================================================
print("=" * 70)
print("(a) Word vs Sentence vs Tweet tokenization")
print("=" * 70)

text = "Dr. Smith's flight to New York was delayed. He tweeted — 'Not happy! 😡 #badservice' at 9:45 a.m."

# --- word_tokenize: Penn Treebank-style; splits contractions (Smith's -> Smith 's),
#     treats punctuation as separate tokens, but does NOT know about emojis/hashtags.
word_tokens = word_tokenize(text)
print("\nWord tokens (word_tokenize):")
print(word_tokens)

# --- sent_tokenize: splits on sentence boundaries; uses a trained Punkt model
#     to handle abbreviations like "Dr." correctly.
sent_tokens = sent_tokenize(text)
print("\nSentence tokens (sent_tokenize):")
for i, s in enumerate(sent_tokens, 1):
    print(f"  {i}. {s}")

# --- TweetTokenizer: designed for social media text. Preserves hashtags,
#     mentions, emoticons, and emojis as single tokens.
tweet_tok = TweetTokenizer()
tweet_tokens = tweet_tok.tokenize(text)
print("\nTweet tokens (TweetTokenizer):")
print(tweet_tokens)

print("\nObservations:")
print("  - word_tokenize splits the emoji awkwardly and breaks Smith's -> [Smith, 's]")
print("  - sent_tokenize correctly keeps 'Dr.' and 'a.m.' inside their sentences.")
print("  - TweetTokenizer keeps '#badservice' and '😡' intact — ideal for social media.")

# =============================================================================
# (b) Custom regex tokenizer: keep contractions, split punctuation
# =============================================================================
print("\n" + "=" * 70)
print("(b) Custom regex tokenizer")
print("=" * 70)

def regex_tokenize(text: str) -> list[str]:
    """
    Regex pattern explained:
      [A-Za-z]+(?:'[A-Za-z]+)?  -> word, optionally followed by an apostrophe-contraction
                                    (e.g., "don't", "it's")
      [0-9]+(?:\\.[0-9]+)?      -> integer or decimal number
      [^\\w\\s]                  -> any single punctuation character (non-word, non-space)
    """
    pattern = r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+(?:\.[0-9]+)?|[^\w\s]"
    return re.findall(pattern, text)

sample = "Don't worry—it's 9:45 a.m. already! Isn't that late?"
custom_tokens = regex_tokenize(sample)
print(f"\nInput : {sample}")
print(f"Output: {custom_tokens}")
print("\nNote: 'Don't' and 'it's' stay whole; punctuation (— ! ? :) are separate tokens.")

# =============================================================================
# (c) Subword tokenization: BERT vs GPT-2
# =============================================================================
print("\n" + "=" * 70)
print("(c) BERT vs GPT-2 subword tokenization")
print("=" * 70)

try:
    from transformers import AutoTokenizer

    sentence = "Tokenization is fundamental to NLP."

    # BERT uses WordPiece tokenization. Subwords start with "##" (e.g., "token", "##ization").
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    bert_ids = bert_tok(sentence).input_ids
    bert_pieces = bert_tok.convert_ids_to_tokens(bert_ids)

    # GPT-2 uses Byte-Pair Encoding (BPE). A leading "Ġ" marks a preceding space.
    gpt_tok = AutoTokenizer.from_pretrained("gpt2")
    gpt_ids = gpt_tok(sentence).input_ids
    gpt_pieces = gpt_tok.convert_ids_to_tokens(gpt_ids)

    print(f"\nSentence: {sentence}")

    print("\nBERT (WordPiece):")
    print(f"  Token IDs : {bert_ids}")
    print(f"  Subwords  : {bert_pieces}")

    print("\nGPT-2 (Byte-Pair Encoding):")
    print(f"  Token IDs : {gpt_ids}")
    print(f"  Subwords  : {gpt_pieces}")

    print("\nWhy different outputs?")
    print("  - BERT adds special tokens [CLS] and [SEP] and uses '##' prefix for")
    print("    continuation subwords (e.g., 'token' + '##ization').")
    print("  - GPT-2 has no [CLS]/[SEP]; its BPE merges bytes and uses 'Ġ'")
    print("    to encode a preceding space. Both are subword schemes but trained")
    print("    on different vocabularies, merge rules, and pre-tokenization logic.")
except ImportError:
    print("\n[Install required] Run: pip install transformers")
