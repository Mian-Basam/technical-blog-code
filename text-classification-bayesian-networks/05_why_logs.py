"""
Part 5 - Why we add logs instead of multiplying.
Multiply 500 probabilities of 0.001 and watch the computer give up (underflow),
then add their logs instead and get a perfectly normal number.
Run:  python 05_why_logs.py
"""
import math
import sys

p = 0.001
n_words = 500

print("Smallest positive float this computer can store:", 5e-324)
print("Smallest 'normal' float:", sys.float_info.min)
print()

# ---------- Multiplying: underflows ----------
product = 1.0
first_zero = None
for i in range(1, n_words + 1):
    product *= p
    if product == 0.0 and first_zero is None:
        first_zero = i
print(f"Product of {n_words} x {p}: {product}")
print(f"The running product became exactly 0 at word {first_zero}")
print()

# ---------- Adding logs: safe ----------
log_sum = sum(math.log(p) for _ in range(n_words))
print(f"Sum of {n_words} x ln({p}) = {log_sum:.1f}   (a normal number)")
print()

# ---------- Logs never change which class wins ----------
food = 3/4 * (3/7)**3 * (1/14)**2      # the Food score from Part 7
sports = 1/4 * (2/9)**5                 # the Sports score from Part 7
print("Raw scores   :", round(food, 6), ">", round(sports, 6), "->", food > sports)
print("Log scores   :", round(math.log(food), 3), ">", round(math.log(sports), 3),
      "->", math.log(food) > math.log(sports))
print()

# ---------- Turning log scores back into probabilities (log-sum-exp trick) ----------
def softmax_from_logs(log_scores):
    m = max(log_scores.values())                       # subtract the max so exp() never underflows
    exp = {c: math.exp(s - m) for c, s in log_scores.items()}
    total = sum(exp.values())
    return {c: v / total for c, v in exp.items()}

# two classes with very long messages: raw products would both be 0.0
log_scores = {"spam": -3453.9, "ham": -3456.2}
print("Raw products would be:", {c: math.exp(s) for c, s in log_scores.items()})
print("Probabilities via log-sum-exp:",
      {c: round(v, 3) for c, v in softmax_from_logs(log_scores).items()})
