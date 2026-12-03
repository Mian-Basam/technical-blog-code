"""
Part 13 - Common student mistakes, each shown WRONG then RIGHT.
  1. Forgetting |V| in the Laplace denominator
  2. Building the vocabulary from test messages too (leakage)
  3. Multiplying probabilities in code (underflow)
  4. Dividing word counts by the number of messages
  5. Drawing arrows effect -> cause, or creating loops
  6. Forgetting to normalise in enumeration
Run:  python 13_common_mistakes.py
"""
import math
from collections import Counter
from itertools import product

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

food = ["pizza burger pizza", "pizza pizza pasta", "pizza fries"]
counts = Counter(w for t in food for w in t.split())
vocab = ["burger", "fries", "goal", "match", "pasta", "pizza"]
total, V = sum(counts.values()), len(vocab)

print("1) Laplace denominator")
wrong = sum((counts[w] + 1) / total for w in vocab)
right = sum((counts[w] + 1) / (total + V) for w in vocab)
print(f"   WRONG (count+1)/total      -> probabilities sum to {wrong:.3f}")
print(f"   RIGHT (count+1)/(total+|V|) -> probabilities sum to {right:.3f}\n")

print("2) Vocabulary leakage")
train = ["win free money", "meeting tomorrow"]
test = ["free lottery prize"]
leaky = CountVectorizer().fit(train + test)            # WRONG: peeks at test words
clean = make_pipeline(CountVectorizer(), MultinomialNB()).fit(train, ["spam", "ham"])
print("   WRONG vocabulary includes test-only words:",
      sorted(set(leaky.get_feature_names_out()) - set(CountVectorizer().fit(train).get_feature_names_out())))
print("   RIGHT pipeline vocabulary (train only):",
      list(clean.named_steps["countvectorizer"].get_feature_names_out()), "\n")

print("3) Underflow")
probs = [0.001] * 500
prod = 1.0
for p in probs:
    prod *= p
print(f"   WRONG multiply 500 probabilities -> {prod}")
print(f"   RIGHT add 500 log-probabilities  -> {sum(math.log(p) for p in probs):.1f}\n")

print("4) Dividing by messages instead of words")
print(f"   WRONG P(pizza|Food) = 5 / {len(food)} messages = {5 / len(food):.3f}  (bigger than 1!)")
print(f"   RIGHT P(pizza|Food) = 5 / {total} words    = {5 / total:.3f}\n")

print("5) Arrows and loops")
right_graph = {"Flu": [], "Fever": ["Flu"]}               # cause -> effect
loop_graph = {"A": ["C"], "B": ["A"], "C": ["B"]}         # A -> B -> C -> A


def has_cycle(parents):
    seen, stack = set(), set()

    def visit(n):
        if n in stack:
            return True
        if n in seen:
            return False
        seen.add(n), stack.add(n)
        found = any(visit(p) for p in parents[n])
        stack.discard(n)
        return found

    return any(visit(n) for n in parents)


print("   Flu -> Fever has a loop?       ", has_cycle(right_graph), "(good: arrows go cause -> effect)")
print("   A -> B -> C -> A has a loop?   ", has_cycle(loop_graph), "(not allowed in a Bayesian network)\n")

print("6) Forgetting to normalise")
P_O, P_T = {True: 0.1, False: 0.9}, {True: 0.2, False: 0.8}
P_L = {(False, False): 0.05, (False, True): 0.8, (True, False): 0.9, (True, True): 0.99}
joint = lambda o, t: P_O[o] * P_T[t] * P_L[(o, t)]       # P(O=o, T=t, L=yes)
p_t_and_l = sum(joint(o, True) for o in [True, False])
p_l = sum(joint(o, t) for o, t in product([True, False], repeat=2))
print(f"   WRONG answer P(T=yes, L=yes)          = {p_t_and_l:.4f}  (a joint probability)")
print(f"   RIGHT answer P(T=yes, L=yes) / P(L=yes) = {p_t_and_l / p_l:.4f}")
