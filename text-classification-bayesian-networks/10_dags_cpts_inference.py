"""
Part 10 - DAGs, CPTs and inference by enumeration.
The "late to class" network:  Overslept -> Late <- Traffic jam
  joint:  P(O, T, L) = P(O) * P(T) * P(L | O, T)
Question: you are late. How likely is a traffic jam?  P(T = yes | L = yes)
Run:  python 10_dags_cpts_inference.py
"""
from itertools import product

# ---------- The DAG: who are each node's parents? ----------
parents = {"O": [], "T": [], "L": ["O", "T"]}


def has_cycle(parents):
    """A DAG must have no loops: depth-first search looking for a back edge."""
    state = {}                                   # 1 = visiting, 2 = done

    def visit(node):
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:
            return False
        state[node] = 1
        if any(visit(p) for p in parents[node]):
            return True
        state[node] = 2
        return False

    return any(visit(n) for n in parents)


print("Late-to-class graph has a cycle?", has_cycle(parents))
print("A -> B -> C -> A has a cycle?   ", has_cycle({"A": ["C"], "B": ["A"], "C": ["B"]}))
print()

# ---------- The CPTs (store only P(... = yes)) ----------
P_O = {True: 0.1, False: 0.9}
P_T = {True: 0.2, False: 0.8}
P_L_given_OT = {(False, False): 0.05, (False, True): 0.8,
                (True, False): 0.9, (True, True): 0.99}


def joint(o, t, l):
    """P(O=o, T=t, L=l) = P(o) * P(t) * P(l | o, t)   (the factorisation)"""
    pl = P_L_given_OT[(o, t)]
    return P_O[o] * P_T[t] * (pl if l else 1 - pl)


# The whole joint table, built from 6 numbers, sums to 1
total = sum(joint(o, t, l) for o, t, l in product([True, False], repeat=3))
print("Sum of all 8 joint rows =", round(total, 6))
print("P(O=no, T=yes, L=yes) =", round(joint(False, True, True), 4))
print()

# ---------- Inference by enumeration ----------
print(" O     T     P(O)*P(T)*P(L=yes|O,T)")
for o, t in product([False, True], repeat=2):
    print(f" {str(o):5} {str(t):5} {joint(o, t, True):.4f}")

p_l = sum(joint(o, t, True) for o, t in product([True, False], repeat=2))   # evidence
p_t_l = sum(joint(o, True, True) for o in [True, False])                     # sum out O
print("\nP(T=yes, L=yes) =", round(p_t_l, 4), " <- joint, NOT the answer yet")
print("P(L=yes)        =", round(p_l, 4))
print("P(T=yes | L=yes) =", round(p_t_l / p_l, 4), " <- divide by P(evidence)")
