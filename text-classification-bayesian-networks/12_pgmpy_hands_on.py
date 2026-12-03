"""
Part 12 - Hands-on: Bayesian networks with pgmpy.
Builds both networks from this series in pgmpy, runs Variable Elimination,
and checks every answer against our own enumeration code from Part 11.
Install: pip install numpy pandas scikit-learn pgmpy   (pgmpy 1.0+ needs Python 3.10+)
Run:     python 12_pgmpy_hands_on.py
"""
import logging

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

try:                                    # pgmpy >= 1.0
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:                     # older pgmpy
    from pgmpy.models import BayesianNetwork as BN

logging.getLogger("pgmpy").setLevel(logging.ERROR)   # hide info messages

# ======================================================================
# 1. The sprinkler network  (Rain -> Sprinkler, Rain -> Wet <- Sprinkler)
# ======================================================================
sprinkler = BN([("Rain", "Sprinkler"), ("Rain", "Wet"), ("Sprinkler", "Wet")])

# state 0 = False, state 1 = True.
# Each ROW is one state of the variable, each COLUMN one combination of parent states
# (the first parent listed in `evidence` changes slowest). Every column sums to 1.
cpd_r = TabularCPD("Rain", 2, [[0.8], [0.2]])
cpd_s = TabularCPD("Sprinkler", 2, [[0.6, 0.99],      # Sprinkler=0 given Rain=0, Rain=1
                                    [0.4, 0.01]],     # Sprinkler=1
                   evidence=["Rain"], evidence_card=[2])
cpd_w = TabularCPD("Wet", 2, [[1.0, 0.2, 0.1, 0.01],  # Wet=0 for (S,R) = 00 01 10 11
                              [0.0, 0.8, 0.9, 0.99]], # Wet=1
                   evidence=["Sprinkler", "Rain"], evidence_card=[2, 2])
sprinkler.add_cpds(cpd_r, cpd_s, cpd_w)
print("Sprinkler model valid?", sprinkler.check_model())
print(cpd_w)

infer = VariableElimination(sprinkler)
print(infer.query(["Rain"], evidence={"Wet": 1}))
print(infer.query(["Sprinkler"], evidence={"Wet": 1, "Rain": 1}))


def p_true(inference, var, evidence):
    """Just the number P(var = 1 | evidence)."""
    return float(inference.query([var], evidence=evidence, show_progress=False).values[1])


# ======================================================================
# 2. The late-to-class network  (Overslept -> Late <- Traffic)
# ======================================================================
late = BN([("Overslept", "Late"), ("Traffic", "Late")])
late.add_cpds(
    TabularCPD("Overslept", 2, [[0.9], [0.1]]),
    TabularCPD("Traffic", 2, [[0.8], [0.2]]),
    TabularCPD("Late", 2,
               [[0.95, 0.20, 0.10, 0.01],     # Late=0 for (O,T) = 00 01 10 11
                [0.05, 0.80, 0.90, 0.99]],    # Late=1
               evidence=["Overslept", "Traffic"], evidence_card=[2, 2]))
print("Late model valid?", late.check_model())
late_infer = VariableElimination(late)

# ======================================================================
# 3. Compare with the hand-written enumeration from Part 11
# ======================================================================
expected = {   # (network, variable, evidence): answer from Parts 10-11
    ("late", "Traffic", ()): 0.200,
    ("late", "Traffic", (("Late", 1),)): 0.603,
    ("late", "Traffic", (("Late", 1), ("Overslept", 1))): 0.216,
    ("late", "Overslept", (("Late", 1), ("Traffic", 1))): 0.121,
    ("sprinkler", "Rain", (("Wet", 1),)): 0.358,
    ("sprinkler", "Sprinkler", (("Wet", 1),)): 0.647,
    ("sprinkler", "Sprinkler", (("Wet", 1), ("Rain", 1))): 0.012,
}
engines = {"late": late_infer, "sprinkler": infer}
print(f"\n{'query':48} {'pgmpy':>7} {'by hand':>8}")
for (net, var, ev), want in expected.items():
    got = p_true(engines[net], var, dict(ev))
    cond = ", ".join(f"{k}={v}" for k, v in ev) or "-"
    ok = "OK" if abs(got - want) < 1e-3 else "MISMATCH"
    print(f"P({var}=1 | {cond})".ljust(48), f"{got:7.3f} {want:8.3f}  {ok}")

# ======================================================================
# 4. Learning CPTs from data instead of typing them in
# ======================================================================
rng = np.random.default_rng(0)
n = 20_000
o = rng.random(n) < 0.1
t = rng.random(n) < 0.2
p_l = np.select([~o & ~t, ~o & t, o & ~t], [0.05, 0.8, 0.9], 0.99)
data = pd.DataFrame({"Overslept": o, "Traffic": t, "Late": rng.random(n) < p_l}).astype(int)

learned = BN([("Overslept", "Late"), ("Traffic", "Late")])
learned.fit(data)                       # maximum likelihood = counting, just like Naive Bayes
print("\nCPT for Late learned from", n, "simulated days:")
cpd = learned.get_cpds("Late")
for o_val in (0, 1):
    for t_val in (0, 1):
        p = cpd.values[1, o_val, t_val]          # P(Late=1 | Overslept=o, Traffic=t)
        print(f"  P(Late=1 | Overslept={o_val}, Traffic={t_val}) = {p:.3f}")
print("  (true values: 0.05, 0.80, 0.90, 0.99)")
