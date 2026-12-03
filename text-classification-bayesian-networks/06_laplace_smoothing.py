"""
Part 6 - Zero counts and Laplace (add-one) smoothing.
  no smoothing : P(w | c) = count(w, c) / total(c)            -> zeros veto a class
  Laplace      : P(w | c) = (count(w, c) + 1) / (total(c) + |V|)
  general      : P(w | c) = (count(w, c) + a) / (total(c) + a|V|)
Run:  python 06_laplace_smoothing.py
"""
import math
from collections import Counter

train = [("pizza burger pizza", "Food"),
         ("pizza pizza pasta", "Food"),
         ("pizza fries", "Food"),
         ("goal match pizza", "Sports")]
classes = ["Food", "Sports"]
vocab = sorted({w for text, _ in train for w in text.split()})
V = len(vocab)

prior = {c: sum(l == c for _, l in train) / len(train) for c in classes}
counts = {c: Counter() for c in classes}
for text, label in train:
    counts[label].update(text.split())
total = {c: sum(counts[c].values()) for c in classes}


def p_word(w, c, alpha):
    return (counts[c][w] + alpha) / (total[c] + alpha * V)


# ---------- Probability tables: raw vs smoothed ----------
print(f"Vocabulary ({V} words):", vocab)
print(f"{'word':8}{'raw Food':>10}{'Laplace Food':>14}{'raw Sports':>12}{'Laplace Sports':>16}")
for w in vocab:
    print(f"{w:8}{p_word(w, 'Food', 0):>10.4f}{p_word(w, 'Food', 1):>14.4f}"
          f"{p_word(w, 'Sports', 0):>12.4f}{p_word(w, 'Sports', 1):>16.4f}")
for c in classes:
    print(f"Sum over vocabulary for {c} (alpha=1): {sum(p_word(w, c, 1) for w in vocab):.4f}")
print()


# ---------- The zero-frequency problem ----------
def product_score(text, c, alpha):
    s = prior[c]
    for w in text.split():
        if w in vocab:                       # unknown words are ignored
            s *= p_word(w, c, alpha)
    return s


test = "pizza pizza pizza goal match"
print(f"Test: {test!r}")
for alpha in [0, 1]:
    scores = {c: product_score(test, c, alpha) for c in classes}
    pred = max(scores, key=scores.get)
    print(f"  alpha={alpha}: Food={scores['Food']:.6f}  Sports={scores['Sports']:.6f}  -> {pred}")

print("\nWhy alpha=0 breaks: P(goal | Food) =", p_word("goal", "Food", 0),
      "-> log of it would be -infinity")

# ---------- Unknown words ----------
print("\n'pizza dragon': 'dragon' is not in the vocabulary, so it is simply skipped:")
print("  Food  =", round(product_score("pizza dragon", "Food", 1), 4),
      "  (same as 'pizza' alone:", round(product_score("pizza", "Food", 1), 4), ")")
