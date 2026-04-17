# NLP Theory Notes — Practical Test Prep

**Programme:** MSc Artificial Intelligence & Machine Learning
**Institution:** Christ (Deemed to be University)
**Course:** Natural Language Processing

> A concise, exam-ready theory companion covering every topic in the syllabus
> and every concept used across the 10 practical programs.

---

## Table of Contents

1. [Introduction to NLP & Computational Linguistics](#1-introduction-to-nlp--computational-linguistics)
2. [Phases of NLP](#2-phases-of-nlp)
3. [Ambiguity in NLP](#3-ambiguity-in-nlp)
4. [Coreference Resolution](#4-coreference-resolution)
5. [Lexical Statistics](#5-lexical-statistics--ttr-lexical-density-treebank-wordnet)
6. [Tokenization](#6-tokenization)
7. [Text Normalization](#7-text-normalization--stopwords-punctuation-cleanup)
8. [Stemming](#8-stemming)
9. [Lemmatization](#9-lemmatization)
10. [Parts of Speech (POS) Tagging](#10-parts-of-speech-pos-tagging)
11. [Named Entity Recognition (NER)](#11-named-entity-recognition-ner)
12. [Parsing — Constituency & Dependency](#12-parsing--constituency--dependency)
13. [N-Gram Language Models](#13-n-gram-language-models)
14. [Text Representation — Overview](#14-text-representation--overview)
15. [Sparse Representations (BoW, Count, TF-IDF)](#15-sparse-representations-bow-count-tf-idf)
16. [Dense Representations (SVD/LSA, Word2Vec, GloVe, FastText, ELMo, GPT)](#16-dense-representations-svdlsa-word2vec-glove-fasttext-elmo-gpt)
17. [Sentence Embeddings (Doc2Vec, SBERT, USE, InferSent)](#17-sentence-embeddings-doc2vec-sbert-use-infersent)
18. [Cosine Similarity & Semantic Search](#18-cosine-similarity--semantic-search)
19. [Quick Revision Cheat Sheet](#19-quick-revision-cheat-sheet)

---

## 1. Introduction to NLP & Computational Linguistics

**Natural Language Processing (NLP)** is the sub-field of Artificial
Intelligence concerned with enabling machines to read, understand, generate,
and reason about human language (English, Hindi, Spanish, …).

**Computational Linguistics** is the scientific study of language from a
computational perspective — it provides the *theory*, while NLP provides the
*engineering*.

### Key Components of NLP

| Component | What it does |
|---|---|
| **Natural Language Understanding (NLU)** | Reads text, extracts meaning, intent, entities. |
| **Natural Language Generation (NLG)** | Converts structured data or internal representations into fluent text. |

### Notable Applications

- Machine Translation (Google Translate, DeepL)
- Search engines (ranking, query understanding)
- Chatbots & virtual assistants (ChatGPT, Siri, Alexa)
- Sentiment analysis (product reviews, social media)
- Speech recognition & text-to-speech
- Information Retrieval, Summarization, Question Answering
- Spam detection, spell checking, auto-completion

---

## 2. Phases of NLP

NLP processes language through a layered pipeline, each layer answering a
different linguistic question.

| Phase | What it handles | Example |
|---|---|---|
| **Phonology** | Sound patterns, phonemes | /kæt/ for "cat" |
| **Morphology / Lexeme** | Word formation from morphemes | "running" = run + ing |
| **Tokenization** | Splitting text into meaningful units | "It's fun." → [It, 's, fun, .] |
| **Syntax** | Grammatical structure of a sentence | Subject + Verb + Object |
| **Semantics** | Literal meaning of words/sentences | "bank" = financial institution or river side? |
| **Discourse** | Relations across sentences | Anaphora, topic shift |
| **Pragmatics** | Meaning in context, intent | "Can you pass the salt?" = request, not ability |

- **Lexeme**: An abstract unit of meaning that groups related word forms.
  ("run", "runs", "running", "ran" all share the lexeme RUN.)

---

## 3. Ambiguity in NLP

Ambiguity is *the* core challenge of NLP — a single string can have multiple
valid interpretations.

### Types of Ambiguity

| Type | Definition | Example |
|---|---|---|
| **Lexical (Word-sense)** | Same word, multiple meanings | *"bank"* — river or financial? |
| **Syntactic (Structural)** | Multiple parse trees | *"I saw the man with the telescope."* |
| **Semantic** | Same structure, multiple meanings | *"He gave her a book on love."* |
| **Pragmatic** | Meaning depends on context/intent | *"It's cold here."* (statement or request to close window?) |
| **Anaphoric** | Unclear pronoun reference | *"John told Mike he was tired."* (who is "he"?) |

### Word-sense Ambiguity

A word with multiple senses (polysemy / homonymy). WordNet tracks these as
**synsets** (synonym sets).

Example: `wordnet.synsets('bear')` returns several synsets — bear (animal),
bear (carry/endure verb), bear (give birth), etc.

### Semantic Similarity Conflicts

Two sentences can share many words yet mean opposite things:
- *"He is a good boy"* vs *"He is not a good boy"* (negation)
- *"Hutton was born in 1726"* vs *"Hutton died in 1726"* (entity confusion)

Simple similarity metrics (Jaccard, cosine on BoW) fail on these cases —
context-aware models (BERT, SBERT) are needed.

---

## 4. Coreference Resolution

The task of identifying all expressions in a text that refer to the **same
real-world entity**.

> *"**Emma** loved her garden. **She** planted roses every spring."*
>
> Coref: **Emma** ↔ **She**

### Reference Types

| Type | Definition | Example |
|---|---|---|
| **Anaphoric** | Refers *back* to a previously mentioned entity. | "Modi visited Delhi. **He** met the PM." |
| **Cataphoric** | Refers *forward* to an entity mentioned later. | "Before **he** spoke, Modi paused." |
| **Exophoric** | Refers to something *outside* the text (real world). | "Look at **that**!" (pointing) |

Coreference is hard because it needs world knowledge, gender/number
agreement, and discourse context.

---

## 5. Lexical Statistics — TTR, Lexical Density, Treebank, WordNet

### Tokens vs Types

- **Token**: every running-word occurrence (counts duplicates).
- **Type**: distinct vocabulary item (case-normalized, de-duplicated).

Example: *"the cat sat on the mat"* → 6 tokens, 5 types.

### Type-Token Ratio (TTR)

$$\text{TTR} = \frac{\text{Number of Types}}{\text{Number of Tokens}}$$

- Range: 0 to 1. Higher ⇒ richer vocabulary.
- **Caveat**: TTR shrinks as text length grows (Heaps' Law) — so don't
  compare TTRs of texts with different lengths directly.

### Lexical Density

$$\text{LD} = \frac{\text{Content Words}}{\text{Total Tokens}} \times 100$$

- **Content words** = Nouns, Verbs, Adjectives, Adverbs (carry meaning).
- **Function words** = articles, prepositions, pronouns, conjunctions (glue).
- Academic prose: ~40–65% density. Casual speech: ~30–40%.

### Treebank

A **treebank** is a parsed corpus where each sentence is annotated with its
syntactic parse tree. Famous example: **Penn Treebank** (English, from Wall
Street Journal). Tagsets like `NN`, `VB`, `JJ`, `RB` come from here.

### WordNet

A large lexical database of English (Princeton). Words are grouped into
**synsets** (synonym sets), each representing a distinct concept. Links
include:
- **Synonymy** (same meaning)
- **Hypernymy** (is-a: dog → mammal)
- **Hyponymy** (kind-of: rose → flower)
- **Meronymy** (part-of: wheel → car)
- **Antonymy** (opposite)

---

## 6. Tokenization

Tokenization splits raw text into smaller **tokens** (words, subwords,
sentences, or characters) — the fundamental input unit for every downstream
NLP task.

### Granularities

| Level | Unit | When to use |
|---|---|---|
| **Sentence** | Full sentences | Document segmentation, translation |
| **Word** | Whitespace/punctuation-split words | Classical NLP, BoW |
| **Subword** | Pieces shorter than words | BERT, GPT — handle OOV & morphology |
| **Character** | Each Unicode character | Languages without spaces (Chinese), OCR |

### Popular Tokenizers (NLTK)

| Tokenizer | Specialty |
|---|---|
| `word_tokenize` | Penn Treebank rules; splits contractions ("Smith's" → ["Smith", "'s"]). |
| `sent_tokenize` | Punkt model; handles abbreviations (Dr., a.m.). |
| `TweetTokenizer` | Preserves hashtags, mentions, emojis — ideal for social text. |
| `RegexpTokenizer` | Custom regex — total control. |
| `MWETokenizer` | Multi-Word Expressions ("New York" → one token). |
| `TreebankWordTokenizer` | Strict Penn Treebank style. |

### Subword Tokenization (Modern)

Modern language models don't use words directly — they split into subwords so
rare words still get meaningful representations.

| Method | Used in | How it works |
|---|---|---|
| **WordPiece** | BERT | Prefix continuation subwords with `##`. |
| **BPE (Byte-Pair Encoding)** | GPT-2, RoBERTa | Iteratively merge the most frequent byte pairs. |
| **SentencePiece / Unigram LM** | T5, XLNet, ALBERT | Trained on raw text without pre-tokenization; handles spaces as a character (`▁`). |

Why subwords?
- Handles **out-of-vocabulary** words by breaking into known pieces.
- Captures **morphology** ("tokenization" → "token" + "##ization").
- Keeps vocabulary small (~30k–50k) vs millions of full words.

---

## 7. Text Normalization — Stopwords, Punctuation, Cleanup

A normalization pipeline turns messy raw text into a consistent format
suitable for downstream models. Typical stages:

1. **Lowercasing** — merges "The"/"the" into one type.
2. **URL / HTML stripping** — removes web noise.
3. **Punctuation removal** — keeps only word characters & spaces.
4. **Digit removal** — optional; dates & prices may carry signal, remove only if irrelevant.
5. **Tokenization** — split into tokens.
6. **Stopword removal** — drop common function words (the, is, of, …).
7. **Stemming / Lemmatization** — reduce words to their base form.

### Stopwords

Very frequent words with low informational value (a, an, the, of, is, was,
and, or, but, …). NLTK provides curated stopword lists for ~20 languages.

Removing them:
- **Pros**: smaller feature space, faster training, clearer topic signals.
- **Cons**: loses information in tasks where word order matters
  (translation, sentiment — "not good" ≠ "good"). Never blindly remove
  stopwords for sequence models (LSTM/Transformers).

---

## 8. Stemming

**Stemming** = rule-based chopping of suffixes to get a rough *stem*
(not necessarily a real word).

- **Fast**, **dictionary-free**, **aggressive**.
- Often produces non-words ("studies" → "studi").
- Ideal for large-scale Information Retrieval where recall matters more
  than linguistic correctness.

### Popular Stemmers

| Stemmer | Aggression | Notes |
|---|---|---|
| **Porter** | Moderate | Classic (Martin Porter, 1980). Good default. |
| **Snowball (Porter2)** | Moderate | Improved Porter; supports multiple languages. |
| **Lancaster (Paice/Husk)** | Very Aggressive | Sometimes over-stems ("caring" → "car"). |
| **Regex-based** | Depends | Custom regex rules — total control. |

Example:
```
Word      Porter    Lancaster   Snowball
running   run       run         run
easily    easili    easy        easili
caring    care      car         care     <-- Lancaster is wrong
```

---

## 9. Lemmatization

**Lemmatization** = dictionary-based reduction to the *lemma* (the canonical
dictionary form of a word). Unlike stemming, the output is always a real word.

- **Slower** than stemming (needs dictionary lookup, POS context).
- **Accurate**: "geese" → "goose", "better" → "good", "flies" → "fly".
- Needs a **POS tag** to disambiguate ("meeting" as noun vs verb).

### Algorithm Sketch

1. Determine the POS of the word (noun / verb / adjective / adverb).
2. Look up the word in a lexicon (e.g., WordNet).
3. Return the dictionary head-form (lemma).

### Stemming vs Lemmatization

| Aspect | Stemming | Lemmatization |
|---|---|---|
| **Output** | Truncated stem (may not be a word) | Real dictionary word |
| **Speed** | Very fast | Slower (lookup + POS) |
| **Needs POS?** | No | Yes, ideally |
| **Accuracy** | Low–Medium | High |
| **Use case** | Search indexing, IR | Chatbots, QA, translation |

---

## 10. Parts of Speech (POS) Tagging

Assigns each token a grammatical category: noun, verb, adjective, …

### Penn Treebank Tagset (subset)

| Tag | Meaning | Example |
|---|---|---|
| NN | Noun (singular) | cat |
| NNS | Noun (plural) | cats |
| NNP | Proper Noun (singular) | Emma |
| VB | Verb (base) | run |
| VBD | Verb (past tense) | ran |
| VBG | Verb (gerund/present participle) | running |
| JJ | Adjective | quick |
| RB | Adverb | quickly |
| DT | Determiner | the, a |
| IN | Preposition / subordinating conj. | in, of |
| PRP | Personal Pronoun | he, she |

### Techniques

- **Rule-based** — handcrafted rules (e.g., Brill tagger).
- **Statistical** — HMM, CRF, MaxEnt (NLTK's default is a perceptron tagger).
- **Neural** — BiLSTM-CRF, Transformers (state-of-the-art).

POS tagging is a prerequisite for lemmatization, parsing, and NER.

---

## 11. Named Entity Recognition (NER)

Identifies and classifies named entities in text — people, organizations,
locations, dates, money, etc.

### Common Entity Types

| Label | Example |
|---|---|
| PERSON | Sundar Pichai, Einstein |
| ORG / ORGANIZATION | Google, IIT Bombay |
| GPE (Geo-Political Entity) | India, Delhi |
| LOCATION | Mount Everest |
| DATE | March 15, 2026 |
| TIME | 9:45 a.m. |
| MONEY | ₹500 Cr, $1000 |
| CARDINAL / QUANTITY | 50, one million |

### Techniques

- **Rule-based / gazetteer lookup** — precise but brittle.
- **CRF / HMM** — classical sequence-labelling.
- **BiLSTM-CRF / Transformers (BERT-NER)** — current state-of-the-art.

### Tools Compared

| Library | Pros | Cons |
|---|---|---|
| **NLTK `ne_chunk`** | Lightweight, teaching-friendly | Coarse; no DATE, MONEY out of the box |
| **spaCy** | Fast, accurate, many entity types | Requires model download |
| **Stanford NER** | High accuracy, Java backend | Heavy; slower setup |
| **Transformers (BERT-NER)** | SOTA accuracy | GPU-hungry, larger to deploy |

---

## 12. Parsing — Constituency & Dependency

**Parsing** = analyzing the syntactic structure of a sentence. Two major
paradigms:

### Constituency Parsing (Phrase-Structure)

- Builds a tree of nested **phrases**: NP, VP, PP, …
- Based on **Context-Free Grammars (CFG)**.
- Uses algorithms: **CYK**, **Earley**, **Chart Parser**.

```
                        S
                    ┌───┴────┐
                   NP        VP
                 ┌─┴─┐     ┌─┴─┐
                DT  NN    VB   PP
                │   │     │   ┌┴┐
                the cat sat  IN NP
                             │ ┌┴┐
                             on DT NN
                                │  │
                               the mat
```

Good for: grammar checking, language teaching, phrase-based MT.

### Dependency Parsing

- Builds a tree of **head-dependent** word-to-word relations.
- No phrase nodes — each edge is labelled with a grammatical relation
  (nsubj, dobj, amod, prep, …).
- Compact; handles free word-order languages (Hindi, Czech) gracefully.

```
          jumps
    ┌───────┼───────┐
  nsubj          prep(over)
   fox              dog
  amod, amod      det, amod
 quick, brown    the, lazy
```

Good for: information extraction, question answering, semantic role
labelling.

### CFG Example

```
S  -> NP VP
NP -> Det N | Det Adj N
VP -> V NP | V PP
PP -> P NP
Det-> 'the'
N  -> 'fox' | 'dog'
Adj-> 'quick' | 'lazy'
V  -> 'jumps'
P  -> 'over'
```

---

## 13. N-Gram Language Models

An **n-gram** is a contiguous sequence of `n` tokens from a text.

| n | Name | Example for "I love NLP" |
|---|---|---|
| 1 | Unigram | (I), (love), (NLP) |
| 2 | Bigram | (I, love), (love, NLP) |
| 3 | Trigram | (I, love, NLP) |

### Probability Estimation

Under the **Markov assumption** of order `n-1`, the probability of the next
word depends only on the previous `n-1` words:

$$P(w_1, w_2, …, w_n) \approx \prod_{i=1}^{n} P(w_i \mid w_{i-1})$$  *(bigram)*

We estimate from corpus counts (**Maximum Likelihood Estimate**):

$$P(w_i \mid w_{i-1}) = \frac{\text{count}(w_{i-1}, w_i)}{\text{count}(w_{i-1})}$$

### Practical Tools (NLTK)

- `ngrams(seq, n)` — sliding window over tokens.
- `FreqDist(ngrams_list)` — frequency count.
- `ConditionalFreqDist(bigrams)` — P(next | prev) tables.

### Use Cases

- Auto-complete / next-word prediction
- Spelling correction
- Text generation (pre-neural era)
- Language identification
- Speech recognition n-gram LMs

### Limitations

- **Sparsity**: most n-grams never appear. Smoothing (Laplace, Kneser-Ney)
  helps.
- **Short context**: cannot capture long-range dependencies — hence the move
  to RNNs, then Transformers.

---

## 14. Text Representation — Overview

To feed text into ML models, we convert it to numerical vectors. Two broad
families:

| Family | Representation | Examples |
|---|---|---|
| **Sparse** | High-dimensional, mostly zeros, each dim = one word | One-Hot, BoW, TF-IDF |
| **Dense** | Low-dimensional, all dims informative, learned embeddings | Word2Vec, GloVe, BERT |

Sparse vectors are **easy to compute but carry no semantics** — "king" and
"queen" are orthogonal. Dense vectors encode **semantic similarity**: cosine
between "king" and "queen" is high, between "king" and "pizza" is low.

---

## 15. Sparse Representations (BoW, Count, TF-IDF)

### One-Hot Encoding

Each word is a unique vector with a single 1 and zeros elsewhere. Vocabulary
of size V ⇒ each token is a V-dimensional vector.

- Pro: simple.
- Con: no similarity, huge dimensionality, no word order.

### Bag of Words (BoW) / CountVectorizer

Represent each document as a vector of **word counts** over the vocabulary.

```
docs = ["NLP is fun", "NLP is hard"]
vocab = [NLP, is, fun, hard]
Doc1 -> [1, 1, 1, 0]
Doc2 -> [1, 1, 0, 1]
```

- Loses word order.
- Treats all words as equally important.

#### `min_df` and `max_df`

- **min_df** = minimum document frequency. Ignore terms in fewer than N docs
  (filters rare, noisy terms).
- **max_df** = maximum document frequency. Ignore terms in more than N docs
  (filters near-stopwords like "the", "is").

### Term Frequency – Inverse Document Frequency (TF-IDF)

Fixes BoW's "every word equally important" flaw.

$$\text{TF}(t, d) = \frac{\text{count of } t \text{ in } d}{\text{total terms in } d}$$

$$\text{IDF}(t) = \log\left(\frac{N}{\text{df}(t)}\right)$$

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

- **High** when a term is *frequent in one doc but rare across the corpus*
  (distinctive).
- **Low** for common words (appear everywhere → low IDF).

**Applications**: search ranking, keyword extraction, document clustering.

---

## 16. Dense Representations (SVD/LSA, Word2Vec, GloVe, FastText, ELMo, GPT)

### Singular Value Decomposition (SVD)

Any real matrix **A** (m×n) can be factorized as:

$$A = U \Sigma V^T$$

- **U** (m×m): left singular vectors.
- **Σ** (m×n): diagonal of singular values (importance scores).
- **Vᵀ** (n×n): right singular vectors.

Keeping only the top-k singular values gives **Truncated SVD** — a low-rank
approximation that captures the most important variance.

### Latent Semantic Analysis (LSA)

LSA = TF-IDF + Truncated SVD.

- Reduces the huge term-document matrix to a dense, low-dim semantic space.
- Uncovers latent topics; handles synonymy (words with similar context
  end up close).
- **Limitations**: linear method, interpretability is poor, doesn't capture
  non-linear patterns.

### Word2Vec (Mikolov et al., 2013)

Shallow neural network that learns dense word vectors by predicting context.

Two architectures:

| Architecture | Predicts | Speed | Best for |
|---|---|---|---|
| **CBoW** (Continuous Bag of Words) | Target word from context | Faster | Small corpora, frequent words |
| **Skip-gram** | Context words from target | Slower | Large corpora, rare words |

Classic vector arithmetic:
```
vec("king") - vec("man") + vec("woman") ≈ vec("queen")
```

Trained with **Negative Sampling** or **Hierarchical Softmax** to avoid the
expensive full softmax over vocabulary.

### GloVe (Pennington et al., Stanford)

"Global Vectors". Factorises the global word-word **co-occurrence matrix**,
combining the advantages of count-based and predictive methods.

### FastText (Facebook, 2016)

Extends Word2Vec: each word is the **sum of its character n-gram vectors**.

- Handles **out-of-vocabulary** words (build from character n-grams).
- Great for morphologically rich languages (Turkish, Finnish, Hindi).

### CoVe (Contextualized Vectors)

Uses BiLSTM encoders from an MT model. Pioneer of *contextual* embeddings
(before ELMo).

### ELMo (Embeddings from Language Models)

BiLSTM language model. Generates **context-dependent** embeddings — same
word gets different vectors in different sentences (e.g., "bank" in a
financial vs river context).

### GPT (Generative Pre-Training) — OpenAI

Transformer-based, left-to-right language model. GPT-1 → GPT-2 → GPT-3 → …

- Pretrained on huge text, fine-tuned or prompted for downstream tasks.
- Paradigm shift: pretrain + fine-tune dominates modern NLP.

### BERT (Bidirectional Encoder Representations from Transformers) — Google

- Transformer encoder pretrained with Masked LM + Next Sentence Prediction.
- Deeply bidirectional — looks at left AND right context simultaneously.
- Backbone of modern NLP: NER, QA, classification, etc.

---

## 17. Sentence Embeddings (Doc2Vec, SBERT, USE, InferSent)

Extensions of word embeddings to map an **entire sentence or paragraph**
into a single vector. Similar sentences end up close in vector space.

### Doc2Vec (Paragraph Vector)

Extension of Word2Vec. Learns a vector per document plus word vectors.
Two variants:
- **PV-DM** (Distributed Memory) — analogous to CBoW.
- **PV-DBOW** (Distributed Bag of Words) — analogous to Skip-gram.

### Sentence-BERT (SBERT)

BERT fine-tuned with a **Siamese network** on Natural Language Inference
(NLI) datasets. Two sentences pass through the same BERT encoder; the
resulting mean-pooled vectors are compared with cosine loss.

- Fast similarity search: encode once, compare many times.
- Drop-in replacement for Word2Vec at the sentence level.

### Universal Sentence Encoder (USE) — Google

Two flavours:
- **Transformer-based** — high accuracy, heavier.
- **Deep Averaging Network (DAN)** — lighter, faster.

Works across many downstream tasks without fine-tuning.

### GloVe-InferSent

Supervised sentence encoder built on top of GloVe embeddings, trained on
SNLI (Stanford NLI).

### Bi-encoder vs Cross-encoder

| Model | Cost | Accuracy | When to use |
|---|---|---|---|
| **Bi-encoder** (SBERT) | Low — encode each sentence independently | Medium | Large-scale retrieval (search, FAQ matching) |
| **Cross-encoder** | High — run the model on (query, candidate) jointly | High | Reranking top-K retrieved candidates |

**Retrieve-and-rerank** combines both: bi-encoder fetches top-K fast;
cross-encoder reranks for precision.

---

## 18. Cosine Similarity & Semantic Search

### Cosine Similarity

$$\text{cosine}(u, v) = \frac{u \cdot v}{\|u\| \; \|v\|}$$

- Range: **-1 to 1**.
- **1** = same direction (maximum similarity).
- **0** = orthogonal (unrelated).
- **-1** = opposite direction.

It measures the **angle** between two vectors, ignoring magnitude — ideal
when document lengths vary (long doc has larger raw counts, but cosine is
length-invariant).

### Why Not Euclidean Distance?

Euclidean distance is sensitive to magnitude. Two documents with the same
topic but different lengths have similar direction but different lengths,
so cosine similarity reflects semantic closeness better.

### Semantic Search Pipeline

1. **Offline**: encode every document into an embedding and store in a
   vector database (FAISS, Pinecone, Weaviate, Milvus).
2. **Online**: encode the query into the same embedding space.
3. Fetch top-K most similar documents by cosine similarity (ANN — Approximate
   Nearest Neighbour).
4. (Optional) rerank with a cross-encoder.

Modern RAG (Retrieval-Augmented Generation) systems (ChatGPT with
knowledge bases) rely on exactly this pipeline.

---

## 19. Quick Revision Cheat Sheet

| Concept | One-line Takeaway |
|---|---|
| **Tokenization** | Split text into minimal processing units. |
| **Types vs Tokens** | Unique vocab vs running words. |
| **TTR** | Types / Tokens — vocabulary richness. |
| **Lexical Density** | Content words / Total × 100. |
| **Stopwords** | Frequent function words; filter for IR, keep for sequence models. |
| **Stemming** | Fast, rule-based suffix chopping → may produce non-words. |
| **Lemmatization** | Dictionary-aware → returns valid base forms. |
| **POS Tagging** | Grammatical category per token; needed for lemmatization, parsing. |
| **NER** | Detect & classify PERSON, ORG, GPE, DATE, …. |
| **Constituency Parsing** | Phrase-structure tree; based on CFG. |
| **Dependency Parsing** | Word-to-word relations; compact; language-agnostic. |
| **N-grams** | Contiguous n-token windows; basis of statistical LMs. |
| **BoW / Count** | Bag-of-words counts; ignores order. |
| **TF-IDF** | Weighs terms by rarity; sparse but informative. |
| **SVD / LSA** | Linear dimensionality reduction → latent topics. |
| **Word2Vec** | Dense word vectors via context prediction (CBoW / Skip-gram). |
| **GloVe** | Matrix-factorisation of co-occurrence counts. |
| **FastText** | Word = sum of character n-grams ⇒ handles OOV. |
| **ELMo / BERT / GPT** | Contextual embeddings from deep neural LMs. |
| **SBERT** | Siamese BERT → sentence-level embeddings. |
| **Cosine Similarity** | Angle-based similarity; length-invariant. |

---

### Recommended Reading

- **Jurafsky & Martin** — *Speech and Language Processing* (Ch. 2, 3, 6, 8, 9).
- **Manning, Raghavan, Schütze** — *Introduction to Information Retrieval*.
- **NLTK Book** — [nltk.org/book](https://www.nltk.org/book/).
- **spaCy 101** — [spacy.io/usage/spacy-101](https://spacy.io/usage/spacy-101).
- **HuggingFace Course** — [huggingface.co/learn/nlp-course](https://huggingface.co/learn/nlp-course).
- **Word2Vec paper** — Mikolov et al., 2013 (*Efficient Estimation of Word Representations in Vector Space*).
- **BERT paper** — Devlin et al., 2018 (*BERT: Pre-training of Deep Bidirectional Transformers*).
- **SBERT paper** — Reimers & Gurevych, 2019 (*Sentence-BERT*).

**Good luck with your practical test!**
