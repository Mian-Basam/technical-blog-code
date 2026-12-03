"""
Part 7 - A full Multinomial Naive Bayes example, step by step.
Classifies "pizza pizza pizza goal match" exactly the way you would on paper,
prints every step, then checks the answer against scikit-learn.
Run:  python 07_full_example_by_hand.py
"""
import math
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

docs = [("pizza burger pizza".split(), "Food"),
        ("pizza pizza pasta".split(), "Food"),
        ("pizza fries".split(), "Food"),
        ("goal match pizza".split(), "Sports")]
classes = ["Food", "Sports"]

# Step 1: priors
prior = {c: sum(k == c for _, k in docs) / len(docs) for c in classes}
# Step 2: vocabulary
vocab = {w for words, _ in docs for w in words}
# Step 3: word totals per class
word_counts = {c: Counter() for c in classes}
for words, c in docs:
    word_counts[c].update(words)
total_words = {c: sum(word_counts[c].values()) for c in classes}


# Step 4: smoothed likelihoods
def p_word(w, c, alpha=1):
    return (word_counts[c][w] + alpha) / (total_words[c] + alpha * len(vocab))


# Step 5: log scores + argmax
def predict(text, alpha=1):
    scores = {}
    for c in classes:
        s = math.log(prior[c])
        for w in text.split():
            if w in vocab:                       # unknown words are ignored
                s += math.log(p_word(w, c, alpha))
        scores[c] = s
    return max(scores, key=scores.get), scores


def posterior(scores):
    """Turn log scores into probabilities that add up to 1."""
    m = max(scores.values())
    e = {c: math.exp(s - m) for c, s in scores.items()}
    z = sum(e.values())
    return {c: v / z for c, v in e.items()}


test = "pizza pizza pizza goal match"
print("Step 1  priors        :", prior)
print("Step 2  vocabulary    :", sorted(vocab), "|V| =", len(vocab))
print("Step 3  word totals   :", total_words)
print("Step 4  likelihoods   :")
for w in ["pizza", "goal", "match"]:
    print(f"          P({w}|Food) = {p_word(w, 'Food'):.4f}   P({w}|Sports) = {p_word(w, 'Sports'):.4f}")
label, scores = predict(test)
print("Step 5  log scores    :", {c: round(s, 3) for c, s in scores.items()})
print("Prediction            :", label)
print("P(class | message)    :", {c: round(p, 3) for c, p in posterior(scores).items()})
print()

# ---------- How alpha changes the answer ----------
print("alpha   P(Food | message)   prediction")
for alpha in [0.01, 0.1, 0.3, 0.6, 1.0, 2.0]:
    lbl, sc = predict(test, alpha)
    print(f"{alpha:<7} {posterior(sc)['Food']:<19.3f} {lbl}")
print()

# ---------- Check with scikit-learn ----------
texts = [" ".join(words) for words, _ in docs]
labels = [c for _, c in docs]
cv = CountVectorizer()
X = cv.fit_transform(texts)
nb = MultinomialNB(alpha=1.0).fit(X, labels)
proba = nb.predict_proba(cv.transform([test]))[0]
print("scikit-learn:", nb.predict(cv.transform([test]))[0],
      {str(c): round(float(p), 3) for c, p in zip(nb.classes_, proba)})

# ---------- Exercise: try it yourself ----------
print("\nExercise 'goal match match':", predict("goal match match")[0])
