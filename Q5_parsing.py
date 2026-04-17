"""
Question 5 — Parsing: Constituency and Dependency
==================================================
(a) Constituency parsing using a CFG + ChartParser.
(b) Dependency parsing with spaCy (token, head, dep, POS).
(c) Differences + one practical application of each.
"""

import nltk
from nltk import CFG, ChartParser

nltk.download('punkt', quiet=True)

sentence = "The quick brown fox jumps over the lazy dog"

# =============================================================================
# (a) Constituency parsing via Context-Free Grammar
# =============================================================================
print("=" * 70)
print("(a) Constituency Parsing (CFG + ChartParser)")
print("=" * 70)

# CFG rules follow the format:  Nonterminal -> rhs1 | rhs2 | ...
# Terminals are quoted (e.g., 'the'); nonterminals are not.
# This grammar is hand-crafted just for THIS sentence.
grammar = CFG.fromstring("""
    S  -> NP VP
    NP -> Det Adj NP | Det Adj Adj NP | Det N | Det Adj N | Det Adj Adj N
    VP -> V PP
    PP -> P NP
    Det -> 'the'
    Adj -> 'quick' | 'brown' | 'lazy'
    N   -> 'fox' | 'dog'
    V   -> 'jumps'
    P   -> 'over'
""")

# ChartParser uses dynamic programming (the Earley/CYK family) to find ALL
# possible parse trees that the grammar allows for the given token sequence.
parser = ChartParser(grammar)

# Grammar was written with lowercase terminals — normalize the input to match.
tokens = sentence.lower().split()

print(f"\nSentence: {sentence}")
print(f"Tokens  : {tokens}\n")
print("Parse tree(s):")
tree_count = 0
for tree in parser.parse(tokens):
    tree_count += 1
    print(tree)
    # tree.pretty_print()  # Uncomment for ASCII tree visualization in terminal

if tree_count == 0:
    print("  No parse found (check grammar vs tokens).")
else:
    print(f"\nFound {tree_count} valid parse(s).")

# =============================================================================
# (b) Dependency parsing with spaCy
# =============================================================================
print("\n" + "=" * 70)
print("(b) Dependency Parsing with spaCy")
print("=" * 70)

try:
    import spacy
    from spacy import displacy

    nlp = spacy.load("en_core_web_sm")
    doc = nlp(sentence + ".")

    # For each token, show:
    #   text  -> the token itself
    #   head  -> the token it depends on (its "parent" in the dependency tree)
    #   dep   -> the syntactic relation (nsubj, dobj, prep, det, amod, ...)
    #   pos   -> coarse part of speech
    print(f"\n{'Token':<10}{'Head':<10}{'Dep':<12}{'POS':<8}")
    print("-" * 40)
    for tok in doc:
        print(f"{tok.text:<10}{tok.head.text:<10}{tok.dep_:<12}{tok.pos_:<8}")

    # displacy renders an SVG dependency graph. serve(...) starts a local
    # web server at http://localhost:5000; render(...) produces raw SVG.
    svg = displacy.render(doc, style="dep", jupyter=False)
    with open("q5_dependency_tree.svg", "w", encoding="utf-8") as f:
        f.write(svg)
    print("\nDependency tree saved as: q5_dependency_tree.svg")
    print("(For live visualization in a notebook: displacy.serve(doc, style='dep'))")
except (ImportError, OSError):
    print("\n[Install required]")
    print("  pip install spacy")
    print("  python -m spacy download en_core_web_sm")

# =============================================================================
# (c) Constituency vs Dependency — comparison and applications
# =============================================================================
print("\n" + "=" * 70)
print("(c) Constituency vs Dependency Parsing")
print("=" * 70)

print("""
CONSTITUENCY PARSING
  - Builds a hierarchical tree of PHRASES (NP, VP, PP, ...).
  - Shows how words GROUP into nested constituents.
  - Based on Context-Free Grammars / Phrase-Structure Grammars.
  - Best for: Grammar checking, compiler-style linguistic analysis,
              teaching syntax, machine translation (phrase-based MT).

DEPENDENCY PARSING
  - Builds a tree of WORD-TO-WORD relationships (head -> dependent).
  - No phrase nodes — each edge has a labeled grammatical relation.
  - Compact, handles free word-order languages (e.g., Hindi) better.
  - Best for: Information extraction, relation extraction, question
              answering, semantic role labelling.

In our example:
  - Constituency tree wraps "the quick brown fox" into a single NP node.
  - Dependency tree points 'quick' and 'brown' AT 'fox' via the `amod`
    relation — no NP node, just labelled edges.
""")
