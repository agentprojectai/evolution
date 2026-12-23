"""Layer 1 — the evolved blueprint (developmental plan of a baby brain).

A blueprint contains ONLY architecture and learning machinery parameters:
module capacities, signal composition, learning/plasticity rates, neuron
budget. It contains NO knowledge: no pattern, no word meaning, no program
can be stored in or derived from a blueprint alone. Knowledge lives in the
brain (lifetime) and culture (population) layers — see brain.py/sandbox.py.
"""
from __future__ import annotations
import random
from typing import Dict

# int fields: name -> (low, high, founder_low, founder_high)
INT_FIELDS = {
    "max_neurons": (16, 240, 28, 80),        # evolvable neuron budget (variable!)
    "pattern_context": (1, 4, 1, 2),         # how much history prediction can use
    "pattern_capacity": (16, 512, 32, 128),  # stored pattern contexts
    "symbol_primitives": (4, 16, 4, 8),      # signal alphabet size
    "signal_length": (1, 3, 1, 2),           # composition slots per signal
    "vocab_capacity": (8, 256, 12, 48),      # learned words it can hold
    "procedure_capacity": (2, 64, 4, 16),    # learned programs it can hold
    "procedure_steps": (1, 8, 2, 4),         # max operations per program
    "machine_registers": (2, 8, 2, 4),       # registers in its inner computer
    "machine_memory": (4, 64, 8, 24),        # memory cells in its inner computer
}
# float fields in [0,1]
FLOAT_FIELDS = [
    "numeric_generalizer",  # 1.0 = has difference-pattern module, 0.0 = not yet
    "learn_rate",           # fraction of experiences actually wired in
    "plasticity",           # tendency to grow new neurons when learning
    "social",               # tendency to broadcast / copy from others
    "explore",              # trial-and-error budget in lifetime practice
    "metabolism",           # efficiency: divides every energy bill
]


def with_defaults(bp: Dict) -> Dict:
    """Fill any missing fields (older saves) with founder-midpoint values.
    Loading stays additive: existing blueprints are never rewritten."""
    out = dict(bp)
    for name, (_lo, _hi, flo, fhi) in INT_FIELDS.items():
        out.setdefault(name, (flo + fhi) // 2)
    for name in FLOAT_FIELDS:
        out.setdefault(name, 0.3)
    return out


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def initial_blueprint(rng: random.Random) -> Dict:
    """A baby-brain plan with small, varied capacities and zero knowledge."""
    bp: Dict = {}
    for name, (_lo, _hi, flo, fhi) in INT_FIELDS.items():
        bp[name] = rng.randint(flo, fhi)
    bp["numeric_generalizer"] = 1.0 if rng.random() < 0.35 else 0.0
    bp["learn_rate"] = rng.uniform(0.35, 0.9)
    bp["plasticity"] = rng.uniform(0.3, 0.9)
    bp["social"] = rng.uniform(0.05, 0.7)
    bp["explore"] = rng.uniform(0.1, 0.8)
    bp["metabolism"] = rng.uniform(0.1, 0.6)
    return bp


def validate_blueprint(bp) -> bool:
    if not isinstance(bp, dict):
        return False
    try:
        for name, (lo, hi, _f1, _f2) in INT_FIELDS.items():
            if not (lo <= int(bp[name]) <= hi):
                return False
        for name in FLOAT_FIELDS:
            if not (0.0 <= float(bp[name]) <= 1.0):
                return False
    except Exception:
        return False
    return True


def cost_factor(bp: Dict) -> float:
    """Energy bill multiplier: efficient metabolism makes everything cheaper."""
    return 1.45 - 0.9 * float(bp.get("metabolism", 0.0))


def mutate(bp: Dict, rng: random.Random, scale: float = 0.12) -> Dict:
    """One inheritance step on the BLUEPRINT only. Learned memories are
    never mutated here — they are not in the blueprint."""
    out = with_defaults(bp)
    for name, (lo, hi, _f1, _f2) in INT_FIELDS.items():
        if rng.random() < 0.35:
            step = max(1, round(rng.gauss(0, (hi - lo) * 0.06)))
            out[name] = int(clamp(int(out[name]) + step, lo, hi))
    for name in FLOAT_FIELDS:
        if rng.random() < 0.4:
            out[name] = clamp(float(out[name]) + rng.gauss(0, scale), 0.0, 1.0)
    if rng.random() < 0.03:  # rare structural flip: gains/loses the generaliser
        out["numeric_generalizer"] = 1.0 - float(out["numeric_generalizer"])
    return out


def crossover(a: Dict, b: Dict, rng: random.Random) -> Dict:
    a, b = with_defaults(a), with_defaults(b)
    out = {}
    for name in list(INT_FIELDS) + FLOAT_FIELDS:
        out[name] = a[name] if rng.random() < 0.5 else b[name]
    return out
