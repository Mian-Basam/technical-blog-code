"""
Part 11 - Explaining away.
A small, general inference-by-enumeration engine, used on two networks:
  1. Late to class :  Overslept -> Late <- Traffic
  2. Sprinkler     :  Rain -> Sprinkler,  Rain -> Wet <- Sprinkler   (textbook numbers)
Run:  python 11_explaining_away.py
"""
from itertools import product


class BayesNet:
    """Yes/no Bayesian network. cpt[node] maps a tuple of parent values -> P(node = True)."""

    def __init__(self, parents, cpt):
        self.parents, self.cpt = parents, cpt
        self.nodes = list(parents)

    def joint(self, world):
        """P(world) = product over nodes of P(node | its parents)."""
        p = 1.0
        for node in self.nodes:
            key = tuple(world[q] for q in self.parents[node])
            p_true = self.cpt[node][key]
            p *= p_true if world[node] else 1 - p_true
        return p

    def query(self, target, evidence):
        """P(target = True | evidence), by listing every matching world and adding them up."""
        hidden = [n for n in self.nodes if n not in evidence]
        num = den = 0.0
        for values in product([True, False], repeat=len(hidden)):
            world = {**evidence, **dict(zip(hidden, values))}
            p = self.joint(world)
            den += p                       # P(evidence)
            if world[target]:
                num += p                   # P(target = True, evidence)
        return num / den


# ---------- 1. Late to class ----------
late = BayesNet(
    parents={"Overslept": [], "Traffic": [], "Late": ["Overslept", "Traffic"]},
    cpt={"Overslept": {(): 0.1},
         "Traffic": {(): 0.2},
         "Late": {(False, False): 0.05, (False, True): 0.8,
                  (True, False): 0.9, (True, True): 0.99}})

print("LATE TO CLASS")
print("  P(Traffic)                      =", round(late.query("Traffic", {}), 3))
print("  P(Traffic | Late)               =", round(late.query("Traffic", {"Late": True}), 3))
print("  P(Traffic | Late, Overslept)    =",
      round(late.query("Traffic", {"Late": True, "Overslept": True}), 3), " <- explained away")
print("  P(Overslept)                    =", round(late.query("Overslept", {}), 3))
print("  P(Overslept | Late)             =", round(late.query("Overslept", {"Late": True}), 3))
print("  P(Overslept | Late, Traffic)    =",
      round(late.query("Overslept", {"Late": True, "Traffic": True}), 3), " <- explained away")
print("  Without seeing Late, are the causes independent?",
      round(late.query("Traffic", {"Overslept": True}), 3), "==", round(late.query("Traffic", {}), 3))
print()

# ---------- 2. Sprinkler ----------
sprinkler = BayesNet(
    parents={"Rain": [], "Sprinkler": ["Rain"], "Wet": ["Sprinkler", "Rain"]},
    cpt={"Rain": {(): 0.2},
         "Sprinkler": {(False,): 0.4, (True,): 0.01},
         "Wet": {(False, False): 0.0, (False, True): 0.8,
                 (True, False): 0.9, (True, True): 0.99}})

print("SPRINKLER")
print("  P(Rain | Wet)                   =", round(sprinkler.query("Rain", {"Wet": True}), 3))
print("  P(Sprinkler)                    =", round(sprinkler.query("Sprinkler", {}), 3))
print("  P(Sprinkler | Wet)              =", round(sprinkler.query("Sprinkler", {"Wet": True}), 3))
print("  P(Sprinkler | Wet, Rain)        =",
      round(sprinkler.query("Sprinkler", {"Wet": True, "Rain": True}), 3), " <- explained away")
