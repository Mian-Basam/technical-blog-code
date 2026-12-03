"""
Part 1 - The big picture.
A 30-line preview of everything in this series:
  half 1: turn messages into word counts and classify them with Naive Bayes
  half 2: describe "what causes what" with a tiny Bayesian network
Run:  python 01_big_picture.py
"""
from itertools import product

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------- Half 1: text classification ----------
messages = ["win a free phone now", "free money claim now",      # spam
            "meeting at 10 tomorrow", "see you at the meeting"]  # normal
labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()            # text -> word counts (bag of words)
X = vectorizer.fit_transform(messages)
model = MultinomialNB(alpha=1.0)          # Naive Bayes with Laplace smoothing
model.fit(X, labels)

new = ["free phone money", "meeting tomorrow"]
for text, label in zip(new, model.predict(vectorizer.transform(new))):
    print(f"{text!r:22} -> {label}")

# ---------- Half 2: a Bayesian network ----------
# Overslept (O) and Traffic jam (T) can each make you Late (L).
P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.80,
       (True, False): 0.90, (True, True): 0.99}

def joint(o, t, late=True):
    p = P_L[(o, t)]
    return P_O[o] * P_T[t] * (p if late else 1 - p)

p_late = sum(joint(o, t) for o, t in product([True, False], repeat=2))
p_traffic_and_late = sum(joint(o, True) for o in [True, False])
print("P(traffic jam | you are late) =", round(p_traffic_and_late / p_late, 3))
