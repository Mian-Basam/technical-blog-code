"""
Part 8 - Build a spam filter with Multinomial Naive Bayes.
1. 16 short messages (8 spam, 8 ham)
2. Hand-check P(spam | "win free money")
3. Train a scikit-learn pipeline, cross-validate, predict new messages
4. See which words the model thinks are spammy
5. Compare members of the Naive Bayes family
Run:  python 08_spam_filter.py
"""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

spam = ["win a free phone now", "claim your free prize money", "cheap loans win cash today",
        "urgent you have won the lottery", "win money fast click here",
        "free gift card claim now", "you won cash prize click the link",
        "get rich fast free money"]
ham = ["meeting at 10 tomorrow", "project deadline moved to monday",
       "please review the report", "lunch at the cafe today", "can you send the notes",
       "class is cancelled tomorrow", "call me when you reach home", "see you at the meeting"]
df = pd.DataFrame({"text": spam + ham, "label": ["spam"] * 8 + ["ham"] * 8})

# ---------- 1. Hand check ----------
cv = CountVectorizer().fit(df["text"])
analyse = cv.build_analyzer()
V = len(cv.vocabulary_)
spam_words = [w for t in spam for w in analyse(t)]
ham_words = [w for t in ham for w in analyse(t)]
print(f"|V| = {V}, spam words = {len(spam_words)}, ham words = {len(ham_words)}")

p_spam, p_ham = 0.5, 0.5
for w in "win free money".split():
    ps = (spam_words.count(w) + 1) / (len(spam_words) + V)
    ph = (ham_words.count(w) + 1) / (len(ham_words) + V)
    print(f"  {w:6} spam {spam_words.count(w)}/{len(spam_words)} -> {ps:.4f}   "
          f"ham {ham_words.count(w)}/{len(ham_words)} -> {ph:.4f}")
    p_spam *= ps
    p_ham *= ph
print(f"P(spam | 'win free money') by hand = {p_spam / (p_spam + p_ham):.3f}\n")

# ---------- 2. The real pipeline ----------
model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
print("4-fold cross-validation accuracy:",
      cross_val_score(model, df["text"], df["label"], cv=4).mean())

model.fit(df["text"], df["label"])
tests = ["win free money", "send the report before the meeting",
         "you won a free lecture", "claim your prize tomorrow"]
for text, (p_h, p_s) in zip(tests, model.predict_proba(tests)):   # columns: ham, spam
    label = "spam" if p_s > 0.5 else "ham"
    print(f"  {text!r:38} -> {label:4}  P(spam)={p_s:.3f}")
print()

# ---------- 3. What did it learn? ----------
nb = model.named_steps["multinomialnb"]
words = model.named_steps["countvectorizer"].get_feature_names_out()
ratio = pd.Series(nb.feature_log_prob_[1] - nb.feature_log_prob_[0], index=words)
print("Most spammy words :", ratio.sort_values(ascending=False).head(5).round(2).to_dict())
print("Most normal words :", ratio.sort_values().head(5).round(2).to_dict())
print()

# ---------- 4. The Naive Bayes family ----------
for name, clf in [("Multinomial", MultinomialNB()), ("Complement", ComplementNB()),
                  ("Bernoulli", BernoulliNB())]:
    pipe = make_pipeline(CountVectorizer(), clf)
    print(f"{name:12} NB  CV accuracy = {cross_val_score(pipe, df['text'], df['label'], cv=4).mean():.2f}")
