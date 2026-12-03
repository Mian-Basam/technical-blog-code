"""
Part 3 - TF-IDF: rare words matter more.
1. Textbook IDF:   idf(w) = ln(N / df(w))
2. scikit-learn's smoothed IDF:  idf(w) = ln((1 + N) / (1 + df(w))) + 1,
   then each row is scaled to length 1
3. Check our hand calculation against TfidfVectorizer
Run:  python 03_tf_idf.py
"""
import math
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["win a free phone now",
        "free pizza tonight",
        "pizza party at home tonight",
        "call me now"]
N = len(docs)

# Use the same tokeniser as scikit-learn so the vocabularies match
analyse = CountVectorizer().build_analyzer()
tokenised = [analyse(d) for d in docs]
vocab = sorted({w for t in tokenised for w in t})

# df(w): in how many messages does w appear?
df = {w: sum(w in t for t in tokenised) for w in vocab}

# ---------- 1. Textbook IDF ----------
print("Textbook idf = ln(N / df)")
for w in ["phone", "win", "free", "now"]:
    print(f"  {w:6} df={df[w]}  idf={math.log(N / df[w]):.3f}")
print()

# ---------- 2. scikit-learn style, by hand, for message 1 ----------
def smooth_idf(w):
    return math.log((1 + N) / (1 + df[w])) + 1

tf = Counter(tokenised[0])                       # term frequency in message 1
raw = {w: tf[w] * smooth_idf(w) for w in tf}     # tf x idf
length = math.sqrt(sum(v * v for v in raw.values()))
by_hand = {w: v / length for w, v in raw.items()}
print("By hand (smoothed idf, row scaled to length 1):")
print("  length =", round(length, 3))
for w, v in sorted(by_hand.items(), key=lambda kv: -kv[1]):
    print(f"  {w:6} {v:.3f}")
print()

# ---------- 3. scikit-learn ----------
tfidf = TfidfVectorizer().fit(docs)
row = tfidf.transform(docs[:1]).toarray()[0]
sk = {str(w): round(float(v), 3) for w, v in zip(tfidf.get_feature_names_out(), row) if v > 0}
print("scikit-learn TfidfVectorizer, message 1:", sk)
print("Match:", all(abs(by_hand[w] - v) < 1e-3 for w, v in sk.items()))
