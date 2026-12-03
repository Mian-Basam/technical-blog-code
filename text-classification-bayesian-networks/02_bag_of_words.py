"""
Part 2 - Turning text into numbers (bag of words).
1. Preprocess by hand: lower-case, tokenise, remove stop words
2. Build a vocabulary and count vectors from scratch
3. Do the same thing with scikit-learn's CountVectorizer
4. Show what a bag forgets (word order) and how bigrams bring some back
Run:  python 02_bag_of_words.py
"""
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

STOP_WORDS = {"a", "an", "the", "is", "at", "to"}


def tokenise(text, remove_stop_words=False):
    """Lower-case the text and cut it into words (tokens)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())   # letters/digits only, punctuation dropped
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


# ---------- 1. Preprocessing, step by step ----------
raw = "Win FREE money, free!"
print("Raw text    :", raw)
print("Lower-case  :", raw.lower())
print("Tokens      :", tokenise(raw))
print("Bag (counts):", dict(Counter(tokenise(raw))))
print()

# ---------- 2. Vocabulary + bag of words from scratch ----------
docs = ["win free money, free!", "meeting tomorrow"]
tokenised = [tokenise(d) for d in docs]
vocab = sorted({w for tokens in tokenised for w in tokens})   # every distinct word
print("Vocabulary V:", vocab, "| |V| =", len(vocab))

rows = []
for tokens in tokenised:
    counts = Counter(tokens)
    rows.append([counts[w] for w in vocab])                     # one number per vocabulary word
print(pd.DataFrame(rows, columns=vocab, index=docs))
print()

# ---------- 3. Same thing with scikit-learn ----------
cv = CountVectorizer()
X = cv.fit_transform(docs)            # fit = build vocabulary, transform = count
print("scikit-learn vocabulary:", list(cv.get_feature_names_out()))
print(pd.DataFrame(X.toarray(), columns=cv.get_feature_names_out(), index=docs))
print("Stored as a sparse matrix:", type(X).__name__)
print()

# Watch out: the default token pattern keeps words of 2+ letters only
cv2 = CountVectorizer().fit(["win a free phone now"])
print("'a' is dropped by default:", list(cv2.get_feature_names_out()))
print()

# ---------- 4. Word order: unigrams vs bigrams ----------
pair = ["dog bites man", "man bites dog"]
uni = CountVectorizer(ngram_range=(1, 1)).fit(pair)
bi = CountVectorizer(ngram_range=(2, 2)).fit(pair)
print("Single words (identical rows):")
print(pd.DataFrame(uni.transform(pair).toarray(), columns=uni.get_feature_names_out(), index=pair))
print("\nWord pairs (rows differ):")
print(pd.DataFrame(bi.transform(pair).toarray(), columns=bi.get_feature_names_out(), index=pair))
