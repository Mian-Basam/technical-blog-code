"""
Generates every figure used in the blog series
"Text Classification & Bayesian Networks, Made Simple".
All numbers are computed from the same data as the example scripts.
Run:  python make_figures.py      -> writes PNGs into ./figures
"""
import math
import os
from collections import Counter
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

NAVY, BLUE, GREEN, GOLD, RED, PURPLE, GREY = (
    "#1b2a4a", "#2b4fd8", "#1a7f5a", "#e0a800", "#c8203a", "#7c3aed", "#c9ced6")
INK, MUTED = "#111827", "#6b7280"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.edgecolor": "#9ca3af", "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "figure.dpi": 100, "savefig.dpi": 160,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, title, body="", color=BLUE, text_color="white", fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none"))
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", color=text_color,
                fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", color=text_color,
                fontsize=fs - 1.5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=text_color,
                fontsize=fs, fontweight="bold")


def arrow(ax, p, q, color=NAVY, lw=2, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def node(ax, x, y, r, label, color, fs=11):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=3))
    ax.text(x, y, label, ha="center", va="center", color="white", fontsize=fs,
            fontweight="bold", zorder=4)


def edge(ax, a, b, r, color=NAVY, lw=2):
    (x1, y1), (x2, y2) = a, b
    d = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    arrow(ax, (x1 + ux * r, y1 + uy * r), (x2 - ux * r, y2 - uy * r), color=color, lw=lw)


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- shared data
FOOD_SPORTS = [("pizza burger pizza", "Food"), ("pizza pizza pasta", "Food"),
               ("pizza fries", "Food"), ("goal match pizza", "Sports")]
FS_VOCAB = ["pizza", "burger", "pasta", "fries", "goal", "match"]
fs_counts = {c: Counter() for c in ["Food", "Sports"]}
for t, c in FOOD_SPORTS:
    fs_counts[c].update(t.split())
fs_total = {c: sum(v.values()) for c, v in fs_counts.items()}


def p_word(w, c, a):
    return (fs_counts[c][w] + a) / (fs_total[c] + a * len(FS_VOCAB))


SPAM = ["win a free phone now", "claim your free prize money", "cheap loans win cash today",
        "urgent you have won the lottery", "win money fast click here",
        "free gift card claim now", "you won cash prize click the link", "get rich fast free money"]
HAM = ["meeting at 10 tomorrow", "project deadline moved to monday", "please review the report",
       "lunch at the cafe today", "can you send the notes", "class is cancelled tomorrow",
       "call me when you reach home", "see you at the meeting"]

P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.8, (True, False): 0.9, (True, True): 0.99}


def late_joint(o, t, l=True):
    p = P_L[(o, t)]
    return P_O[o] * P_T[t] * (p if l else 1 - p)


# ============================================================ Part 1: roadmap
def fig_roadmap():
    fig, ax = blank(12, 4.6)
    ax.text(0.2, 4.25, "Half 1 · Teach a computer to read", fontsize=13, fontweight="bold", color=BLUE)
    steps1 = [("Text", "raw messages"), ("Bag of words", "count words"), ("TF-IDF", "weight rare words"),
              ("Naive Bayes", "score each class"), ("Smoothing", "logs + add-one"),
              ("Spam filter", "real classifier")]
    x = 0.2
    for i, (t, b) in enumerate(steps1):
        box(ax, x, 2.75, 1.78, 1.1, t, b, color=BLUE if i < 5 else NAVY, fs=10.5)
        if i < 5:
            arrow(ax, (x + 1.8, 3.3), (x + 1.98, 3.3))
        x += 2.0
    ax.text(0.2, 2.15, "Half 2 · Reason about causes", fontsize=13, fontweight="bold", color=GREEN)
    steps2 = [("Why BNs?", "joint tables explode"), ("DAG + CPTs", "arrows + small tables"),
              ("Inference", "evidence → belief"), ("Explaining away", "causes compete"),
              ("pgmpy", "do it in code")]
    x = 0.2
    for i, (t, b) in enumerate(steps2):
        box(ax, x, 0.65, 2.2, 1.1, t, b, color=GREEN if i < 4 else NAVY, fs=10.5)
        if i < 4:
            arrow(ax, (x + 2.22, 1.2), (x + 2.42, 1.2))
        x += 2.42
    ax.text(0.2, 0.2, "Both halves rest on one idea: Bayes' rule, P(cause | clue) ∝ P(clue | cause) · P(cause)",
            fontsize=11, color=MUTED, style="italic")
    save(fig, "01-series-roadmap.png")


def fig_bayes_rule():
    fig, ax = blank(10, 2.6)
    box(ax, 0.2, 0.7, 2.6, 1.3, "Old belief", "P(c)  — the prior", color=GREY, text_color=INK)
    ax.text(3.05, 1.35, "×", fontsize=26, ha="center", va="center", color=INK)
    box(ax, 3.3, 0.7, 3.0, 1.3, "How well the clue fits", "P(x | c) — the likelihood", color=GOLD, text_color=INK)
    ax.text(6.55, 1.35, "∝", fontsize=26, ha="center", va="center", color=INK)
    box(ax, 6.8, 0.7, 3.0, 1.3, "New belief", "P(c | x) — the posterior", color=GREEN)
    ax.text(5, 2.35, "Bayes' rule in one picture", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(5, 0.25, "∝ means \"proportional to\": compute it for every class, then divide by the total",
            ha="center", fontsize=10, color=MUTED)
    save(fig, "01-bayes-rule.png")


# ============================================================ Part 2: bag of words
def fig_bow_pipeline():
    fig, ax = blank(12, 2.4)
    steps = [("Raw text", "“Win FREE money,\nfree!”", NAVY), ("1. Lower-case", "“win free money,\nfree!”", BLUE),
             ("2. Tokenise", "[win, free,\nmoney, free]", PURPLE), ("3. Vocabulary", "{free, money,\nwin, ...}", GOLD),
             ("4. Count vector", "free=2, money=1,\nwin=1, others=0", GREEN)]
    x = 0.15
    for i, (t, b, c) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 0.35), 2.1, 1.6, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="none"))
        tc = INK if c == GOLD else "white"
        ax.text(x + 1.05, 1.62, t, ha="center", va="center", color=tc, fontweight="bold", fontsize=11)
        ax.text(x + 1.05, 0.95, b, ha="center", va="center", color=tc, fontsize=10)
        if i < 4:
            arrow(ax, (x + 2.12, 1.15), (x + 2.33, 1.15))
        x += 2.37
    save(fig, "02-bow-pipeline.png")


def fig_bow_matrix():
    docs = ["win free money, free!", "meeting tomorrow", "free meeting tomorrow"]
    cv = CountVectorizer().fit(docs)
    X = cv.transform(docs).toarray()
    words = cv.get_feature_names_out()
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.imshow(X, cmap="Blues", vmin=0, vmax=3, aspect="auto")
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            ax.text(j, i, X[i, j], ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if X[i, j] >= 2 else INK)
    ax.set_xticks(range(len(words)), words, fontsize=11)
    ax.set_yticks(range(len(docs)), [f"“{d}”" for d in docs], fontsize=11)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Each message becomes one row of word counts (|V| = 5 columns)", pad=30)
    save(fig, "02-bow-matrix.png")


def fig_bigrams():
    pair = ["dog bites man", "man bites dog"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.6), gridspec_kw={"width_ratios": [3, 4], "wspace": 0.55})
    for ax, (ng, title, cmap) in zip(axes, [((1, 1), "Single words: rows are IDENTICAL", "Reds"),
                                            ((2, 2), "Word pairs (bigrams): rows DIFFER", "Greens")]):
        cv = CountVectorizer(ngram_range=ng).fit(pair)
        X = cv.transform(pair).toarray()
        ax.imshow(X, cmap=cmap, vmin=0, vmax=1.6, aspect="auto")
        for i in range(2):
            for j in range(X.shape[1]):
                ax.text(j, i, X[i, j], ha="center", va="center", fontsize=14, fontweight="bold")
        ax.set_xticks(range(X.shape[1]), cv.get_feature_names_out(), fontsize=10)
        ax.set_yticks(range(2), [f"“{p}”" for p in pair])
        ax.xaxis.tick_top()
        ax.set_title(title, pad=28)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "02-bigrams.png")


# ============================================================ Part 3: TF-IDF
def fig_tfidf():
    words = ["phone", "win", "free", "now"]
    df = [1, 1, 2, 2]
    N = 4
    idf = [math.log((1 + N) / (1 + d)) + 1 for d in df]
    length = math.sqrt(sum(v * v for v in idf))
    w = [v / length for v in idf]
    cols = [GREEN, GREEN, GOLD, GOLD]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    b = axes[0].bar(words, df, color=cols)
    axes[0].bar_label(b, [f"{d} of 4" for d in df], fontweight="bold")
    axes[0].set_title("In how many of the 4 messages?")
    axes[0].set_yticks([0, 1, 2])
    axes[0].set_ylim(0, 2.4)
    b = axes[1].bar(words, w, color=cols)
    axes[1].bar_label(b, [f"{v:.3f}" for v in w], fontweight="bold")
    axes[1].set_title("TF-IDF weight in message 1")
    axes[1].set_ylim(0, 0.7)
    fig.suptitle("Rare words (green) get a higher weight than common ones (gold)", y=1.02, fontsize=12)
    save(fig, "03-tfidf-weights.png")


def fig_idf_curve():
    N = 100
    df = np.arange(1, N + 1)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(df, np.log(N / df), color=BLUE, lw=2.5, label="textbook: ln(N / df)")
    ax.plot(df, np.log((1 + N) / (1 + df)) + 1, color=GOLD, lw=2.5, ls="--",
            label="scikit-learn: ln((1+N)/(1+df)) + 1")
    ax.annotate("word in 1 message:\nbiggest weight", (1, math.log(N)), (12, 4.3),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=10)
    ax.annotate("word in every message:\nweight 0 (textbook)", (100, 0), (62, 1.6),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=10)
    ax.set_xlabel("df = number of messages (out of N = 100) that contain the word")
    ax.set_ylabel("idf weight")
    ax.set_title("The rarer the word, the bigger its IDF")
    ax.legend(frameon=False)
    save(fig, "03-idf-curve.png")


# ============================================================ Part 4: Multinomial NB
def fig_nb_story():
    fig, ax = blank(12, 2.8)
    box(ax, 0.2, 0.85, 2.3, 1.2, "1. Pick a class", "with probability P(c)", color=NAVY)
    arrow(ax, (2.55, 1.45), (3.15, 1.45))
    box(ax, 3.2, 0.85, 2.5, 1.2, "2. Open that class's", "bag of words  P(w | c)", color=PURPLE)
    arrow(ax, (5.75, 1.45), (6.35, 1.45))
    x = 6.45
    for w in ["free", "win", "money", "free", "now"]:
        ax.add_patch(FancyBboxPatch((x, 1.2), 0.95, 0.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#ede9fe", ec=PURPLE, lw=1.5))
        ax.text(x + 0.475, 1.45, w, ha="center", va="center", fontweight="bold", color=INK)
        x += 1.08
    ax.text(9.0, 0.75, "3. pull each word independently — order ignored", ha="center", color=MUTED, fontsize=10.5)
    ax.text(6, 2.5, "The (silly but useful) story Multinomial Naive Bayes tells about how a message is written",
            ha="center", fontsize=12, fontweight="bold", color=INK)
    save(fig, "04-nb-story.png")


def fig_nb_likelihoods():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, c, col in zip(axes, ["Food", "Sports"], [GOLD, BLUE]):
        vals = [fs_counts[c][w] / fs_total[c] for w in FS_VOCAB]
        b = ax.bar(FS_VOCAB, vals, color=col)
        ax.bar_label(b, [f"{fs_counts[c][w]}/{fs_total[c]}" for w in FS_VOCAB], fontsize=10)
        ax.set_title(f"P(word | {c}) = count / {fs_total[c]} words in class")
        ax.set_ylim(0, 0.75)
    axes[0].set_ylabel("probability")
    fig.suptitle("Training is just counting words in each class", y=1.02)
    save(fig, "04-nb-likelihoods.png")


# ============================================================ Part 5: logs
def fig_underflow():
    p, n = 0.001, 500
    prod, prods, first_zero = 1.0, [], None
    for i in range(1, n + 1):
        prod *= p
        prods.append(prod)
        if prod == 0 and first_zero is None:
            first_zero = i
    log10 = [math.log10(v) if v > 0 else np.nan for v in prods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(range(1, n + 1), log10, color=RED, lw=2.5)
    axes[0].axvline(first_zero, color=INK, ls="--", lw=1)
    axes[0].text(first_zero + 8, -150, f"from word {first_zero} on,\nstored as exactly 0", color=RED, fontweight="bold")
    axes[0].set_title("Multiplying 0.001 × 0.001 × …", color=RED)
    axes[0].set_xlabel("number of words")
    axes[0].set_ylabel("log10 of stored product")
    axes[0].set_xlim(0, n)
    logs = np.cumsum([math.log(p)] * n)
    axes[1].plot(range(1, n + 1), logs, color=GREEN, lw=2.5)
    axes[1].scatter([n], [logs[-1]], color=GREEN, zorder=3)
    axes[1].annotate(f"500 words: {logs[-1]:.1f}\n(a normal number)", (n, logs[-1]), (290, -900),
                     color=GREEN, fontweight="bold", arrowprops=dict(arrowstyle="->", color=GREEN))
    axes[1].set_title("Adding ln(0.001) + ln(0.001) + …", color=GREEN)
    axes[1].set_xlabel("number of words")
    axes[1].set_ylabel("sum of natural logs")
    save(fig, "05-underflow.png")


def fig_halving():
    fig, ax = plt.subplots(figsize=(9, 3.3))
    k = np.arange(0, 12)
    size = 0.5 ** k
    ax.bar(k, size, color=GOLD)
    for i in [0, 3, 6, 10]:
        ax.text(i, size[i] + 0.03, f"{size[i]:.4g}", ha="center", fontsize=9)
    ax.set_xticks(k, [f"{i}" for i in k])
    ax.set_xlabel("how many times you halved the slice  ←  this count is the log (base ½)")
    ax.set_ylabel("slice size")
    ax.set_title("The slice shrinks toward nothing; the count of halvings just goes up by 1")
    save(fig, "05-halving.png")


# ============================================================ Part 6: smoothing
def fig_smoothing():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    x = np.arange(len(FS_VOCAB))
    for ax, c, col in zip(axes, ["Food", "Sports"], [GOLD, BLUE]):
        raw = [p_word(w, c, 0) for w in FS_VOCAB]
        lap = [p_word(w, c, 1) for w in FS_VOCAB]
        ax.bar(x - 0.2, raw, 0.4, color=GREY, label="no smoothing: count / total")
        ax.bar(x + 0.2, lap, 0.4, color=col, label=f"Laplace: (count + 1) / (total + 6)")
        for i, v in enumerate(raw):
            if v == 0:
                ax.text(i - 0.2, 0.01, "0!", ha="center", color=RED, fontweight="bold")
        ax.set_xticks(x, FS_VOCAB)
        ax.set_title(f"P(word | {c})   ({fs_total[c]} words in class)", color=col)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("probability")
    save(fig, "06-smoothing.png")


def fig_zero_veto():
    fig, ax = blank(11, 2.3)
    items = [("P(Food)", "0.75", GREY), ("pizza", "0.625", GOLD), ("pizza", "0.625", GOLD),
             ("pizza", "0.625", GOLD), ("goal", "0", RED), ("match", "0", RED)]
    x = 0.2
    for i, (t, v, c) in enumerate(items):
        box(ax, x, 0.8, 1.25, 1.0, t, v, color=c, text_color=INK if c != RED else "white", fs=11)
        if i < len(items) - 1:
            ax.text(x + 1.38, 1.3, "×", fontsize=18, ha="center", va="center")
        x += 1.5
    ax.text(x - 0.05, 1.3, "=  0", fontsize=20, fontweight="bold", color=RED, va="center")
    ax.text(5.5, 0.3, "Without smoothing, one unseen word wipes out the whole Food score",
            ha="center", color=MUTED, fontsize=11)
    save(fig, "06-zero-veto.png")


# ============================================================ Part 7: full example
def nb_scores(text, a):
    prior = {"Food": 0.75, "Sports": 0.25}
    return {c: math.log(prior[c]) + sum(math.log(p_word(w, c, a)) for w in text.split()) for c in prior}


def fig_log_breakdown():
    pieces = {}
    for c, prior in [("Food", 0.75), ("Sports", 0.25)]:
        pieces[c] = [math.log(prior), 3 * math.log(p_word("pizza", c, 1)),
                     math.log(p_word("goal", c, 1)), math.log(p_word("match", c, 1))]
    labels = ["ln P(class)", "3 × ln P(pizza)", "ln P(goal)", "ln P(match)"]
    cols = [MUTED, GOLD, BLUE, GREEN]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for row, c in enumerate(["Food", "Sports"]):
        left = 0
        for v, col, lab in zip(pieces[c], cols, labels):
            ax.barh(row, v, left=left, color=col, label=lab if row == 0 else None)
            if abs(v) > 0.5:
                ax.text(left + v / 2, row, f"{v:.2f}", ha="center", va="center", color="white", fontweight="bold")
            left += v
        ax.text(left - 0.15, row, f"total = {left:.3f}", ha="right", va="center", fontweight="bold",
                color=GREEN if c == "Food" else RED)
    ax.set_yticks([0, 1], ["Food", "Sports"])
    ax.set_xlim(-12, 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("log score (closer to 0 = better)")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "07-log-score-breakdown.png")


def fig_alpha_curve():
    alphas = np.logspace(-3, 1, 200)
    pf = []
    for a in alphas:
        s = nb_scores("pizza pizza pizza goal match", a)
        m = max(s.values())
        e = {c: math.exp(v - m) for c, v in s.items()}
        pf.append(e["Food"] / sum(e.values()))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(alphas, pf, color=GOLD, lw=2.8)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.axvline(1, color=GREEN, ls=":", lw=1.5)
    ax.text(1.08, 0.08, "α = 1 (Laplace)\nP(Food) = 0.690", color=GREEN, fontweight="bold")
    ax.text(0.0013, 0.55, "above the line → predict Food", color=MUTED, fontsize=9.5)
    ax.text(0.0013, 0.42, "below → predict Sports", color=MUTED, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlabel("smoothing strength α (log scale)")
    ax.set_ylabel("P(Food | message)")
    ax.set_title("How much you smooth changes the answer for “pizza pizza pizza goal match”")
    ax.set_ylim(0, 1)
    save(fig, "07-alpha-curve.png")


# ============================================================ Part 8: spam filter
def spam_model():
    model = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
    model.fit(SPAM + HAM, ["spam"] * 8 + ["ham"] * 8)
    return model


def fig_spam_words():
    model = spam_model()
    nb = model.named_steps["multinomialnb"]
    words = model.named_steps["countvectorizer"].get_feature_names_out()
    ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    order = np.argsort(ratio)
    pick = list(order[:6]) + list(order[-8:])
    pick = sorted(pick, key=lambda i: ratio[i])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    vals = [ratio[i] for i in pick]
    b = ax.barh([words[i] for i in pick], vals, color=[RED if v > 0 else GREEN for v in vals])
    ax.bar_label(b, [f"{v:+.2f}" for v in vals], padding=3, fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-2, 2)
    ax.set_xlabel("ln P(word | spam) − ln P(word | normal)")
    ax.set_title("What the filter learned: red pushes to spam, green to normal")
    save(fig, "08-spam-words.png")


def fig_spam_new():
    model = spam_model()
    tests = ["win free money", "send the report before the meeting", "you won a free lecture",
             "claim your prize tomorrow"]
    ps = model.predict_proba(tests)[:, 1]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    b = ax.barh([f"“{t}”" for t in tests], ps, color=[RED if p > 0.5 else GREEN for p in ps])
    ax.bar_label(b, [f"P(spam) = {p:.3f}" for p in ps], padding=3, fontsize=10, fontweight="bold")
    ax.axvline(0.5, color=MUTED, ls="--")
    ax.set_xlim(0, 1.25)
    ax.invert_yaxis()
    ax.set_xlabel("probability of spam")
    ax.set_title("New messages the filter has never seen")
    save(fig, "08-spam-new-messages.png")


def fig_spam_pipeline():
    fig, ax = blank(12, 2.4)
    steps = [("16 messages", "8 spam · 8 ham", NAVY), ("CountVectorizer", "|V| = 52 words", PURPLE),
             ("MultinomialNB", "α = 1", BLUE), ("predict_proba", "P(ham), P(spam)", GREEN)]
    x = 0.3
    for i, (t, b, c) in enumerate(steps):
        box(ax, x, 0.55, 2.45, 1.3, t, b, color=c, fs=12)
        if i < 3:
            arrow(ax, (x + 2.5, 1.2), (x + 2.95, 1.2))
        x += 3.0
    ax.text(6, 2.15, "make_pipeline(CountVectorizer(), MultinomialNB()) — vocabulary is learned from training data only",
            ha="center", fontsize=10.5, color=MUTED)
    save(fig, "08-spam-pipeline.png")


# ============================================================ Part 9: why BNs
def fig_param_growth():
    n = np.arange(1, 31)
    full = 2.0 ** n - 1
    bn = [sum(2 ** min(i, 2) for i in range(k)) for k in n]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(n, full, color=RED, lw=2.5, label="full joint table: 2ⁿ − 1")
    ax.plot(n, bn, color=GREEN, lw=2.5, label="Bayesian network, ≤ 2 parents each")
    ax.set_yscale("log")
    ax.annotate(f"n = 30: {int(full[-1]):,}", (30, full[-1]), (14, 3e8), color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.annotate(f"n = 30: {bn[-1]}", (30, bn[-1]), (22, 3e3), color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_xlabel("number of yes/no variables n")
    ax.set_ylabel("numbers to store (log scale)")
    ax.set_title("A full table explodes; a Bayesian network stays small")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "09-parameter-growth.png")


def fig_nb_vs_bn():
    fig, ax = blank(11, 3.3)
    ax.text(2.6, 3.05, "Naive Bayes: one cause, no links", ha="center", fontweight="bold", color=INK)
    node(ax, 2.6, 2.3, 0.38, "Class", NAVY, 10)
    for i, w in enumerate(["x₁", "x₂", "x₃", "x₄"]):
        x = 1.1 + i
        node(ax, x, 0.7, 0.33, w, PURPLE)
        edge(ax, (2.6, 2.3), (x, 0.7), 0.38)
    ax.text(8.2, 3.05, "Bayesian network: any sensible arrows", ha="center", fontweight="bold", color=INK)
    pos = {"Rain": (7.0, 2.3), "Sprinkler": (9.4, 2.3), "Wet": (8.2, 0.7)}
    for k, (x, y) in pos.items():
        node(ax, x, y, 0.48, k, {"Rain": BLUE, "Sprinkler": GOLD, "Wet": GREEN}[k], 9.5)
    edge(ax, pos["Rain"], pos["Sprinkler"], 0.48)
    edge(ax, pos["Rain"], pos["Wet"], 0.48)
    edge(ax, pos["Sprinkler"], pos["Wet"], 0.48)
    ax.plot([5.3, 5.3], [0.3, 3.1], color=GREY, lw=1)
    save(fig, "09-nb-vs-bn.png")


# ============================================================ Part 10: DAGs
def fig_dag_rules():
    fig, ax = blank(12, 3.3)
    ax.text(2.0, 3.05, "Naive Bayes is a tiny BN", ha="center", fontweight="bold")
    node(ax, 2.0, 2.2, 0.4, "Spam", NAVY, 10)
    for i, w in enumerate(["free", "win", "money", "meet"]):
        x = 0.55 + i * 0.97
        node(ax, x, 0.65, 0.38, w, PURPLE, 9)
        edge(ax, (2.0, 2.2), (x, 0.65), 0.4)
    ax.text(6.0, 3.05, "NOT allowed: a loop", ha="center", fontweight="bold", color=RED)
    pa, pb, pc = (6.0, 2.3), (5.0, 0.7), (7.0, 0.7)
    for p, l in [(pa, "A"), (pb, "B"), (pc, "C")]:
        node(ax, *p, 0.36, l, BLUE)
    edge(ax, pa, pb, 0.36, RED)
    edge(ax, pb, pc, 0.36, RED)
    edge(ax, pc, pa, 0.36, RED)
    ax.text(6.0, 1.25, "loop!", ha="center", color=RED, fontweight="bold")
    ax.text(10.0, 3.05, "Arrows go cause → effect", ha="center", fontweight="bold")
    node(ax, 9.0, 2.1, 0.38, "Flu", BLUE, 10)
    node(ax, 11.0, 2.1, 0.38, "Fever", GOLD, 9.5)
    edge(ax, (9.0, 2.1), (11.0, 2.1), 0.38, GREEN)
    ax.text(10.0, 2.35, "✓ right", ha="center", color=GREEN, fontweight="bold")
    node(ax, 9.0, 0.75, 0.38, "Flu", BLUE, 10)
    node(ax, 11.0, 0.75, 0.38, "Fever", GOLD, 9.5)
    edge(ax, (11.0, 0.75), (9.0, 0.75), 0.38, RED)
    ax.text(10.0, 1.0, "✗ wrong", ha="center", color=RED, fontweight="bold")
    save(fig, "10-dag-rules.png")


def fig_late_dag():
    fig, ax = blank(11, 4.6)
    o, t, l = (2.4, 3.3), (8.6, 3.3), (5.5, 1.1)
    node(ax, *o, 0.65, "Overslept", BLUE, 11)
    node(ax, *t, 0.65, "Traffic\njam", GOLD, 11)
    node(ax, *l, 0.65, "Late to\nclass", GREEN, 11)
    edge(ax, o, l, 0.65)
    edge(ax, t, l, 0.65)
    kw = dict(family="DejaVu Sans Mono", fontsize=9.5, va="center",
              bbox=dict(boxstyle="round,pad=0.4", fc="#f3f4f6", ec=GREY))
    ax.text(0.4, 2.3, "P(O = yes) = 0.10", **kw)
    ax.text(8.6, 2.3, "P(T = yes) = 0.20", **kw)
    ax.text(6.4, 0.85, "P(L=yes | O=no,  T=no ) = 0.05\nP(L=yes | O=no,  T=yes) = 0.80\n"
                       "P(L=yes | O=yes, T=no ) = 0.90\nP(L=yes | O=yes, T=yes) = 0.99", **kw)
    ax.text(5.5, 4.35, "The “late to class” network: a DAG + one table (CPT) per node", ha="center",
            fontweight="bold", fontsize=12.5)
    ax.text(5.5, 0.15, "no arrow between Overslept and Traffic: they don't affect each other",
            ha="center", color=MUTED, fontsize=10)
    save(fig, "10-late-to-class-dag.png")


def fig_enumeration():
    rows = [(False, False), (False, True), (True, False), (True, True)]
    vals = [late_joint(o, t) for o, t in rows]
    labels = [f"O={'yes' if o else 'no'}\nT={'yes' if t else 'no'}" for o, t in rows]
    total = sum(vals)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    cols = [GREY, GOLD, GREY, GOLD]
    b = axes[0].bar(labels, vals, color=cols)
    axes[0].bar_label(b, [f"{v:.4f}" for v in vals], fontweight="bold")
    axes[0].set_title(f"Joint rows with L = yes (sum = {total:.4f})")
    axes[0].set_ylabel("P(O, T, L = yes)")
    axes[0].set_ylim(0, 0.2)
    axes[0].text(1.5, 0.182, "gold rows: T = yes → 0.1638", ha="center", color="#9a7400", fontweight="bold")
    b = axes[1].bar(["before\n(prior)", "after you\nare late"], [0.2, vals[1] / total + vals[3] / total],
                    color=[GREY, GOLD])
    axes[1].bar_label(b, ["0.200", f"{(vals[1] + vals[3]) / total:.3f}"], fontweight="bold")
    axes[1].set_title("Belief in a traffic jam")
    axes[1].set_ylim(0, 0.75)
    save(fig, "10-enumeration.png")


# ============================================================ Part 11: explaining away
def fig_explaining_away():
    def q(target, ev):
        num = den = 0.0
        for o, t, l in product([True, False], repeat=3):
            w = {"O": o, "T": t, "L": l}
            if any(w[k] != v for k, v in ev.items()):
                continue
            p = late_joint(o, t, l)
            den += p
            num += p if w[target] else 0
        return num / den
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, (target, other, name, col) in zip(axes, [("T", "O", "traffic jam", GOLD), ("O", "T", "overslept", BLUE)]):
        vals = [q(target, {}), q(target, {"L": True}), q(target, {"L": True, other: True})]
        oname = "overslept" if other == "O" else "traffic"
        b = ax.bar(["no evidence", "you are late", f"late AND\n{oname}"], vals, color=[GREY, col, RED])
        ax.bar_label(b, [f"{v:.3f}" for v in vals], fontweight="bold")
        ax.set_title(f"P({name})")
        ax.set_ylim(0, 0.75)
    fig.suptitle("Being late raises both causes; confirming one cause pushes the other back down", y=1.03)
    save(fig, "11-explaining-away.png")


def fig_sprinkler_dag():
    fig, ax = blank(11, 4.4)
    r, s, w = (2.2, 3.2), (5.5, 3.2), (3.85, 1.0)
    node(ax, *r, 0.6, "Rain", BLUE, 12)
    node(ax, *s, 0.6, "Sprinkler", GOLD, 10)
    node(ax, *w, 0.6, "Grass\nwet", GREEN, 11)
    edge(ax, r, s, 0.6)
    edge(ax, r, w, 0.6)
    edge(ax, s, w, 0.6)
    kw = dict(family="DejaVu Sans Mono", fontsize=9.5, va="center",
              bbox=dict(boxstyle="round,pad=0.4", fc="#f3f4f6", ec=GREY))
    ax.text(0.1, 2.15, "P(R = yes) = 0.2", **kw)
    ax.text(6.4, 3.5, "P(S=yes | R=no ) = 0.40\nP(S=yes | R=yes) = 0.01", **kw)
    ax.text(5.6, 1.3, "P(W=yes | S=no,  R=no ) = 0.00\nP(W=yes | S=no,  R=yes) = 0.80\n"
                      "P(W=yes | S=yes, R=no ) = 0.90\nP(W=yes | S=yes, R=yes) = 0.99", **kw)
    ax.text(5.5, 4.25, "The textbook sprinkler network:  P(R, S, W) = P(R) · P(S | R) · P(W | S, R)",
            ha="center", fontweight="bold", fontsize=12)
    save(fig, "11-sprinkler-dag.png")


def fig_sprinkler_beliefs():
    vals = [0.322, 0.647, 0.012]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    b = ax.bar(["before evidence", "grass is wet", "wet AND it rained"], vals, color=[GREY, GOLD, RED])
    ax.bar_label(b, [f"{v:.3f}" for v in vals], fontweight="bold")
    ax.set_title("P(sprinkler was on): rain explains the wet grass away")
    ax.set_ylim(0, 0.8)
    save(fig, "11-sprinkler-beliefs.png")


# ============================================================ Part 12: pgmpy
def fig_pgmpy_workflow():
    fig, ax = blank(12.5, 2.5)
    steps = [("1. DAG", "BN([edges...])", NAVY), ("2. CPTs", "TabularCPD(...)", PURPLE),
             ("3. Attach", "model.add_cpds(...)", BLUE), ("4. Check", "model.check_model()", GOLD),
             ("5. Ask", "VariableElimination\n.query(...)", GREEN)]
    x = 0.15
    for i, (t, b, c) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 0.45), 2.2, 1.45, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="none"))
        tc = INK if c == GOLD else "white"
        ax.text(x + 1.1, 1.5, t, ha="center", va="center", color=tc, fontweight="bold", fontsize=12)
        ax.text(x + 1.1, 0.9, b, ha="center", va="center", color=tc, fontsize=9, family="DejaVu Sans Mono")
        if i < 4:
            arrow(ax, (x + 2.22, 1.17), (x + 2.43, 1.17))
        x += 2.47
    ax.text(6.25, 2.25, "Building and querying a Bayesian network in pgmpy", ha="center", fontweight="bold", fontsize=12.5)
    save(fig, "12-pgmpy-workflow.png")


def fig_cpd_layout():
    fig, ax = plt.subplots(figsize=(9, 3.4))
    data = np.array([[1.0, 0.2, 0.1, 0.01], [0.0, 0.8, 0.9, 0.99]])
    ax.imshow(data, cmap="Greens", vmin=0, vmax=1.4, aspect="auto")
    for i in range(2):
        for j in range(4):
            ax.text(j, i, f"{data[i, j]:g}", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_xticks(range(4), ["S=0, R=0", "S=0, R=1", "S=1, R=0", "S=1, R=1"])
    ax.set_yticks(range(2), ["Wet = 0 (row)", "Wet = 1 (row)"])
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("each COLUMN = one combination of parents (first parent, Sprinkler, changes slowest)\n"
                  "every column adds up to 1", color=MUTED)
    ax.set_title("How TabularCPD(\"Wet\", 2, values, evidence=[\"Sprinkler\", \"Rain\"]) is laid out", pad=30)
    save(fig, "12-tabularcpd-layout.png")


# ============================================================ Part 13: mistakes
def fig_mistakes():
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    food_tot, V = 8, 6
    cnt = {"pizza": 5, "burger": 1, "pasta": 1, "fries": 1, "goal": 0, "match": 0}
    panels = [
        ("1. Laplace denominator", ["(c+1)/total", "(c+1)/(total+|V|)"],
         [sum((v + 1) / food_tot for v in cnt.values()), 1.0], "sum of probabilities", "{:.2f}"),
        ("2. Vocabulary leakage", ["vocab from\ntrain + test", "vocab from\ntrain only"], [7, 5],
         "words in vocabulary", "{:.0f}"),
        ("3. Multiply vs add logs", ["multiply 500\nprobabilities", "add 500\nlogs"], [0.0, 1.0],
         "", None),
        ("4. Divide by…", ["messages\n5 / 3", "words\n5 / 8"], [5 / 3, 5 / 8], "P(pizza | Food)", "{:.3f}"),
        ("5. Arrow direction", ["Fever → Flu", "Flu → Fever"], [0, 1], "", None),
        ("6. Normalise!", ["P(T, L)\nforgot to divide", "P(T | L)\n÷ P(L)"], [0.1638, 0.6026],
         "answer", "{:.4f}"),
    ]
    for ax, (title, labels, vals, ylabel, fmt) in zip(axes.flat, panels):
        ax.set_title(title)
        if fmt is None:
            ax.axis("off")
            for k, (lab, good) in enumerate(zip(labels, [False, True])):
                x = 0.25 + k * 0.5
                ax.add_patch(FancyBboxPatch((x - 0.2, 0.25), 0.4, 0.5, boxstyle="round,pad=0.02,rounding_size=0.05",
                                            fc=GREEN if good else RED, ec="none", transform=ax.transAxes))
                ax.text(x, 0.58, lab, ha="center", va="center", color="white", fontweight="bold",
                        transform=ax.transAxes, fontsize=10)
                ax.text(x, 0.36, ("✓ " if good else "✗ ") + ("−3453.9" if title.startswith("3") and good else
                        "0.0" if title.startswith("3") else "cause → effect" if good else "effect → cause"),
                        ha="center", va="center", color="white", transform=ax.transAxes, fontsize=10)
            continue
        b = ax.bar(labels, vals, color=[RED, GREEN])
        ax.bar_label(b, [fmt.format(v) for v in vals], fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals) * 1.25)
        if title.startswith("4"):
            ax.axhline(1, color=MUTED, ls="--", lw=1)
            ax.text(1.45, 1.03, "probabilities\ncan't exceed 1", color=MUTED, fontsize=8.5, ha="right")
    fig.suptitle("Six common mistakes: red = wrong, green = right", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "13-common-mistakes.png")


if __name__ == "__main__":
    for f in [fig_roadmap, fig_bayes_rule, fig_bow_pipeline, fig_bow_matrix, fig_bigrams, fig_tfidf,
              fig_idf_curve, fig_nb_story, fig_nb_likelihoods, fig_underflow, fig_halving, fig_smoothing,
              fig_zero_veto, fig_log_breakdown, fig_alpha_curve, fig_spam_words, fig_spam_new,
              fig_spam_pipeline, fig_param_growth, fig_nb_vs_bn, fig_dag_rules, fig_late_dag,
              fig_enumeration, fig_explaining_away, fig_sprinkler_dag, fig_sprinkler_beliefs,
              fig_pgmpy_workflow, fig_cpd_layout, fig_mistakes]:
        f()
