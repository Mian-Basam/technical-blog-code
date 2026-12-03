"""
Part 9 - Why Bayesian networks?
Count how many numbers we must store to describe n yes/no variables:
  full joint table      : 2**n - 1
  Bayesian network      : sum over nodes of 2**(number of parents)
Run:  python 09_why_bayesian_networks.py
"""
from itertools import product


def full_joint_size(n):
    """One probability per combination, minus 1 because they must sum to 1."""
    return 2 ** n - 1


def bn_size(n, max_parents=2):
    """Each yes/no node needs one number per combination of its parents' values.
    Node i can have at most min(i, max_parents) parents (earlier nodes only, so no loops)."""
    return sum(2 ** min(i, max_parents) for i in range(n))


print(f"{'n':>3} {'full joint table':>18} {'BN (<= 2 parents)':>18}")
for n in [3, 5, 10, 20, 30]:
    print(f"{n:>3} {full_joint_size(n):>18,} {bn_size(n):>18,}")
print()

# ---------- The full joint table really is a list of every combination ----------
names = ["Overslept", "Traffic", "Late"]
rows = list(product([False, True], repeat=len(names)))
print(f"A full joint table over {names} has {len(rows)} rows:")
for r in rows:
    print("  ", dict(zip(names, r)))
print("We only need", full_joint_size(3), "of them; the last is 1 minus the rest.")
print("The 'late to class' network needs 1 + 1 + 4 =", 1 + 1 + 4, "numbers.")
