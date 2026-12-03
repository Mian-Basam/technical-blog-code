"""
Part 4 - Multinomial Naive Bayes: the two kinds of numbers it learns.
  prior       P(c)     = messages in class c / all messages
  likelihood  P(w | c) = times w appears in class c / total words in class c
and the scoring rule
  score(c) = log P(c) + sum over words of count(w) * log P(w | c)
(No smoothing yet - that is Part 6. Here the test message only uses seen words.)
Run:  python 04_multinomial_naive_bayes.py
"""
import math
from collections import Counter

train = [("pizza burger pizza", "Food"),
         ("pizza pizza pasta", "Food"),
         ("pizza fries", "Food"),
         ("goal match pizza", "Sports")]
classes = ["Food", "Sports"]

# ---------- Training = counting ----------
prior = {c: sum(label == c for _, label in train) / len(train) for c in classes}
word_counts = {c: Counter() for c in classes}
for text, label in train:
    word_counts[label].update(text.split())
total_words = {c: sum(word_counts[c].values()) for c in classes}

print("Priors P(c):", prior)
print("Total words per class:", total_words, " <- divide by WORDS, not messages")
for c in classes:
    probs = {w: f"{n}/{total_words[c]} = {n / total_words[c]:.3f}" for w, n in word_counts[c].items()}
    print(f"P(w | {c}):", probs)
print()


# ---------- Scoring = adding logs ----------
def score(text, c):
    s = math.log(prior[c])                                 # how common the class is
    for w, n in Counter(text.split()).items():
        s += n * math.log(word_counts[c][w] / total_words[c])  # how typical each word is, n times
    return s


test = "pizza pizza"
scores = {c: score(test, c) for c in classes}
print(f"Test message: {test!r}")
for c, s in scores.items():
    print(f"  score({c}) = {s:.3f}")
print("Prediction (argmax):", max(scores, key=scores.get))
