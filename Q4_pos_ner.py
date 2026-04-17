"""
Question 4 — POS Tagging and Named Entity Recognition
======================================================
(a) POS tagging with NLTK; extract all proper nouns (NNP).
(b) NER using nltk.ne_chunk -> PERSON, ORGANIZATION, GPE, DATE.
(c) NER using spaCy en_core_web_sm and tabular comparison with NLTK.
"""

import nltk
import pandas as pd

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('maxent_ne_chunker_tab', quiet=True)
nltk.download('words', quiet=True)

from nltk import word_tokenize, pos_tag, ne_chunk
from nltk.tree import Tree

sentence = "Sundar Pichai, CEO of Google, announced a new office in Bengaluru on March 15, 2026."

# =============================================================================
# (a) POS tagging with NLTK
# =============================================================================
print("=" * 70)
print("(a) POS Tagging with NLTK")
print("=" * 70)

# Tokenize first — pos_tag works on a list of tokens, not a raw string.
tokens = word_tokenize(sentence)
tags = pos_tag(tokens)

print("\nToken -> POS tag:")
for tok, tag in tags:
    print(f"  {tok:<12} -> {tag}")

# NNP = Proper noun (singular) in the Penn Treebank tagset.
# These are usually names of people, places, or organizations.
proper_nouns = [tok for tok, tag in tags if tag == 'NNP']
print(f"\nProper nouns (NNP): {proper_nouns}")

# =============================================================================
# (b) Named Entity Recognition with NLTK ne_chunk
# =============================================================================
print("\n" + "=" * 70)
print("(b) NER with NLTK ne_chunk")
print("=" * 70)

# ne_chunk returns a parse Tree where named entities are subtrees labelled
# with their entity type (PERSON, ORGANIZATION, GPE, LOCATION, etc.).
ner_tree = ne_chunk(tags)

# Walk the tree and collect entities by type.
nltk_entities = {"PERSON": [], "ORGANIZATION": [], "GPE": [], "DATE": []}
for subtree in ner_tree:
    if isinstance(subtree, Tree):
        label = subtree.label()
        entity = " ".join(tok for tok, _ in subtree.leaves())
        if label in nltk_entities:
            nltk_entities[label].append(entity)

print("\nNLTK extracted entities:")
for label, ents in nltk_entities.items():
    print(f"  {label:<13}: {ents}")

print("\nNote: NLTK's ne_chunk does NOT recognise DATE entities natively;")
print("it focuses on PERSON/ORGANIZATION/GPE/LOCATION/FACILITY.")

# =============================================================================
# (c) NER with spaCy and tabular comparison
# =============================================================================
print("\n" + "=" * 70)
print("(c) NER with spaCy + Comparison Table")
print("=" * 70)

try:
    import spacy

    # en_core_web_sm is a small, fast English pipeline with NER enabled.
    # Install once: python -m spacy download en_core_web_sm
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(sentence)

    spacy_entities = [(ent.text, ent.label_) for ent in doc.ents]
    print("\nspaCy extracted entities:")
    for text, label in spacy_entities:
        print(f"  {text:<20} -> {label}")

    # Flatten the NLTK dict of lists into (entity, label) pairs for tabular view.
    nltk_flat = [(ent, lbl) for lbl, lst in nltk_entities.items() for ent in lst]

    comp_df = pd.DataFrame({
        "NLTK Entities":  [f"{e} ({l})" for e, l in nltk_flat]  + [""] * max(0, len(spacy_entities) - len(nltk_flat)),
        "spaCy Entities": [f"{e} ({l})" for e, l in spacy_entities] + [""] * max(0, len(nltk_flat) - len(spacy_entities)),
    })
    print("\nSide-by-side comparison:")
    print(comp_df.to_string(index=False))

    print("\nComments:")
    print("  - spaCy recognizes DATE ('March 15, 2026') and CARDINAL numbers that")
    print("    NLTK misses out of the box.")
    print("  - spaCy is generally more accurate and covers more entity types")
    print("    (GPE, ORG, PERSON, DATE, MONEY, CARDINAL, etc.).")
    print("  - NLTK is lighter and rule/classifier based; good for teaching")
    print("    but outperformed by spaCy's statistical model in practice.")
except (ImportError, OSError):
    print("\n[Install required]")
    print("  pip install spacy")
    print("  python -m spacy download en_core_web_sm")
