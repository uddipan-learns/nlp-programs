# NLP Practical Test — Question Bank

**Programme:** MSc Artificial Intelligence & Machine Learning
**Institution:** Christ (Deemed to be University)
**Course:** Natural Language Processing
**Max. Marks per Question:** 15 (5 × 3 sub-parts)
**Instructions:** Each question contains three sub-parts carrying 5 marks each. Write clean, executable Python code with brief inline explanations, expected output/observations, and a concluding remark where asked.

---

## Question 1 — Corpus Exploration & Lexical Statistics

Using any built-in NLTK corpus (e.g., `gutenberg`, `reuters`, or `brown`):

**(a) [5 M]** Load the `austen-emma.txt` file from the Gutenberg corpus. Display the first 100 tokens, the total number of word tokens, and the total number of unique word types (case-insensitive).

**(b) [5 M]** Compute and report the **Type–Token Ratio (TTR)** and **Lexical Density** of the text. Clearly state the formulas used and interpret what the values reveal about the richness of the vocabulary.

**(c) [5 M]** Use `FreqDist` to plot the top 20 most frequent tokens in the corpus after removing stopwords and punctuation. Comment on how stopword removal alters the frequency distribution.

---

## Question 2 — Tokenization Techniques

**(a) [5 M]** Take the paragraph:
> *"Dr. Smith's flight to New York was delayed. He tweeted — 'Not happy! 😡 #badservice' at 9:45 a.m."*
>
> Apply **word tokenization**, **sentence tokenization**, and **TweetTokenizer**. Compare the outputs and highlight the differences in handling abbreviations, emojis, and hashtags.

**(b) [5 M]** Implement a **regex-based tokenizer** that retains contractions (e.g., *don't*, *it's*) as single tokens and treats punctuation as separate tokens.

**(c) [5 M]** Use the Hugging Face `AutoTokenizer` with **`bert-base-uncased`** and **`gpt2`** on the sentence *"Tokenization is fundamental to NLP."*. Display the token IDs and subword pieces, and explain why BERT and GPT produce different tokenizations.

---

## Question 3 — Stemming and Lemmatization

**(a) [5 M]** For the words: `["running", "flies", "better", "studies", "geese", "easily", "caring", "leaves"]`, apply **PorterStemmer**, **LancasterStemmer**, and **SnowballStemmer**. Present the results in a tabular form (pandas DataFrame).

**(b) [5 M]** Apply **WordNetLemmatizer** on the same list with appropriate POS tags (noun, verb, adjective, adverb). Compare the lemmatized output with the stemmed output from part (a).

**(c) [5 M]** Write a short comparative analysis (≈ 5–6 lines) explaining when stemming is preferable to lemmatization and vice versa, supporting your argument with specific examples from your output.

---

## Question 4 — POS Tagging and Named Entity Recognition

**(a) [5 M]** Given the sentence:
> *"Sundar Pichai, CEO of Google, announced a new office in Bengaluru on March 15, 2026."*
>
> Perform **POS tagging** using `nltk.pos_tag` and display each token with its tag. Identify all proper nouns (NNP).

**(b) [5 M]** Apply **Named Entity Recognition** using `nltk.ne_chunk` and extract entities categorized as `PERSON`, `ORGANIZATION`, `GPE`, and `DATE`.

**(c) [5 M]** Repeat NER using **spaCy (`en_core_web_sm`)** and tabulate a comparison of the entities extracted by NLTK vs. spaCy. Comment on accuracy and coverage.

---

## Question 5 — Parsing: Constituency and Dependency

**(a) [5 M]** For the sentence *"The quick brown fox jumps over the lazy dog."*, define a **Context-Free Grammar (CFG)** using `nltk.CFG` and parse the sentence using `ChartParser`. Display the parse tree.

**(b) [5 M]** Perform **dependency parsing** using spaCy on the same sentence. Print each token with its head, dependency relation, and POS tag. Visualize the dependency tree using `displacy`.

**(c) [5 M]** Explain the differences between **constituency parsing** and **dependency parsing** with reference to the outputs you generated. State one practical NLP application best suited for each.

---

## Question 6 — Text Preprocessing Pipeline

Given the raw text:
> *"The Government of India, on 15th August 2025, announced ₹500 Cr funding!!! Visit https://india.gov.in for details… #Independence @PMOIndia."*

**(a) [5 M]** Build a preprocessing pipeline that performs the following in sequence: lowercasing, URL removal, punctuation removal, digit removal, tokenization, and stopword removal. Display the output after each stage.

**(b) [5 M]** Apply **WordNet lemmatization** to the cleaned tokens and compute the **Token Ratio** and **Lexical Density** of the processed text.

**(c) [5 M]** Wrap the entire pipeline inside a reusable function `clean_text(text: str) -> list[str]` and demonstrate it on three new sample sentences.

---

## Question 7 — N-Gram Language Modelling

**(a) [5 M]** For the sentence *"You shall know a word by the company it keeps."*, generate and print all **unigrams, bigrams, and trigrams** using `nltk.util.ngrams`.

**(b) [5 M]** Build a **bigram frequency distribution** for the first 500 words of the `austen-emma` corpus. Display the 10 most common bigrams.

**(c) [5 M]** Using conditional frequency distribution (`nltk.ConditionalFreqDist`), predict the **next most likely word** after the word *"she"* in the same corpus. Explain the probabilistic reasoning in 2–3 sentences.

---

## Question 8 — Sparse Text Representation (BoW, Count, TF-IDF)

Consider the corpus:
```python
docs = [
  "NLP is a field of Computer Science and Linguistics",
  "NLP is fun",
  "NLP makes humans and computers interact"
]
```

**(a) [5 M]** Apply **CountVectorizer** and display the resulting document–term matrix as a pandas DataFrame with feature names as columns.

**(b) [5 M]** Re-apply `CountVectorizer` with `min_df=2` and `max_df=2`. Explain how these parameters have pruned the vocabulary.

**(c) [5 M]** Apply **TfidfVectorizer** on the same corpus, display the TF-IDF matrix, and identify the token with the **highest TF-IDF weight** across all documents. Justify why that token scored highest.

---

## Question 9 — Dense Representations: SVD / LSA & Word2Vec

**(a) [5 M]** Construct a term–document matrix for the three documents in Q8 using `CountVectorizer`. Apply **TruncatedSVD** with `n_components=2` and display the reduced 2-D representation of each document.

**(b) [5 M]** Train a **Word2Vec (Skip-gram)** model on the following tokenized sentences using `gensim`:
```python
sentences = [["i","love","nlp"], ["i","love","ai"],
             ["nlp","is","interesting"], ["ai","is","powerful"]]
```
Print the 50-dimensional embedding for the word *"nlp"* and retrieve the top-3 most similar words.

**(c) [5 M]** Briefly contrast **CBoW vs. Skip-gram** architectures (≈ 5 lines) with respect to training objective, data size suitability, and handling of rare words. Support with observations from your model.

---

## Question 10 — Sentence Embedding & Semantic Similarity

Using the `sentence-transformers` library with the model `bert-base-nli-mean-tokens`:

**(a) [5 M]** Encode the following five sentences into sentence embeddings:
```
1. "James Hutton is often viewed as the first modern geologist."
2. "In 1785 he presented a paper titled Theory of the Earth."
3. "Hutton proposed that the Earth was perpetually being formed."
4. "Machine learning is transforming healthcare."
5. "Deep learning models require huge datasets."
```
Display the shape of the embedding matrix.

**(b) [5 M]** Define a **cosine similarity** function and compute the similarity between the query *"Who is known as the father of modern geology?"* and each of the five sentences. Rank the sentences in descending order of similarity.

**(c) [5 M]** Interpret the results: which sentences ranked highest and why? Discuss one limitation of using sentence-level cosine similarity for information retrieval and propose one improvement (e.g., re-ranking, hybrid retrieval, or fine-tuning).

---

### Evaluation Rubric (per 5-mark sub-part)

| Criterion | Marks |
|---|---|
| Correct, executable code | 2 |
| Accurate output / screenshots | 1 |
| Conceptual explanation / interpretation | 1 |
| Code quality, comments, formatting | 1 |

**All the best!**
