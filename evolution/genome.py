"""Genome definition.

Every organism is born with ZERO useful intelligence.  Genes start near 0 and
can only rise if the organisms carrying them earn enough energy (food + paid
cognitive work) to survive and reproduce, while spending little enough on
thinking / moving / sensing that they do not go bankrupt (energy <= 0 == death).

Genes are plain floats in [0, 1] so they serialise trivially to JSON and can
move between the 20 GitHub-Actions shard VMs as small artifacts.
"""
from __future__ import annotations
import random
from typing import Dict, List

GENES: List[str] = [
    "metabolism",    # energy efficiency of all activity (higher = cheaper brain)
    "perception",    # sensing radius + ability to tell food from toxin
    "learning",      # within-lifetime adaptation speed
    "memory",        # remembered food patches, learned maps
    "planning",      # search depth (maze solving, lookahead movement)
    "abstraction",   # pattern / symbolic rules (sequences, arithmetic, code)
    "language",      # sharing remembered knowledge with neighbours
    "code",          # program-synthesis primitives unlocked + search budget
    "tool_use",      # amplifies planning/code search efficiency
    "sociality",     # tendency to interact / share (costs energy)
    "curiosity",     # exploration when nothing is sensed
    "robustness",    # tolerance of toxins / harsh seasons, lifespan
    "fertility",     # probability of reproducing when energy is sufficient
]

# Intelligence is a *composite* of cognitive genes only.  Metabolism and
# robustness keep an organism alive, but they are not intelligence.
INTELLIGENCE_WEIGHTS: Dict[str, float] = {
    "perception": 0.08,
    "learning": 0.12,
    "memory": 0.12,
    "planning": 0.20,
    "abstraction": 0.16,
    "language": 0.10,
    "code": 0.12,
    "tool_use": 0.10,
}  # sums to 1.0

STAGES = [
    (0.00, "0 · Reflex cell"),
    (0.08, "1 · Associative learner"),
    (0.22, "2 · Remembering forager"),
    (0.38, "3 · Planner"),
    (0.55, "4 · Symbolic thinker"),
    (0.70, "5 · Linguistic / code-capable"),
    (0.85, "6 · Agentic coder"),
]

GENE_BOUNDS = {g: (0.0, 1.0) for g in GENES}


def clamp(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else float(v)


def initial_genome(rng: random.Random) -> Dict[str, float]:
    """Pure single cells: no planning, no abstraction, no language, no code.

    Small variation in metabolism / curiosity / robustness exists so selection
    has something to act on in generation 0, exactly like standing variation
    in a real microbial population.
    """
    return {
        "metabolism": clamp(rng.uniform(0.05, 0.45)),
        "perception": clamp(rng.uniform(0.00, 0.08)),
        "learning":   clamp(rng.uniform(0.02, 0.10)),
        "memory":     clamp(rng.uniform(0.00, 0.08)),
        "planning":   clamp(rng.uniform(0.00, 0.05)),
        "abstraction": 0.0,
        "language":   0.0,
        "code":       0.0,
        "tool_use":   0.0,
        "sociality":  clamp(rng.uniform(0.00, 0.10)),
        "curiosity":  clamp(rng.uniform(0.15, 0.60)),
        "robustness": clamp(rng.uniform(0.10, 0.40)),
        "fertility":  clamp(rng.uniform(0.25, 0.60)),
    }


def derived(g: Dict[str, float]) -> Dict:
    intel = sum(INTELLIGENCE_WEIGHTS[k] * g.get(k, 0.0) for k in INTELLIGENCE_WEIGHTS)
    stage = 0
    for i, (thr, _name) in enumerate(STAGES):
        if intel >= thr:
            stage = i
    return {
        "intelligence": intel,
        "stage": stage,
        "stage_name": STAGES[stage][1],
        "planning_depth": int(round(g.get("planning", 0.0) * 5)),
        "perception_radius": 1.0 + g.get("perception", 0.0) * 6.5,
        "memory_slots": int(g.get("memory", 0.0) * 24),
        # Cheap brains: metabolic efficiency divides every energy bill.
        "cost_factor": 1.55 - 1.05 * g.get("metabolism", 0.0),
        "efficiency": g.get("metabolism", 0.0),
    }


def mutate(g: Dict[str, float], rng: random.Random,
           rate: float = 0.35, scale: float = 0.09,
           macromutation_rate: float = 0.015) -> Dict[str, float]:
    child = dict(g)
    for gene in GENES:
        if rng.random() < rate:
            child[gene] = clamp(child[gene] + rng.gauss(0.0, scale))
        if rng.random() < macromutation_rate:
            child[gene] = clamp(child[gene] + rng.gauss(0.0, scale * 3.2))
    return child


def crossover(a: Dict[str, float], b: Dict[str, float], rng: random.Random) -> Dict[str, float]:
    return {gene: (a[gene] if rng.random() < 0.5 else b[gene]) for gene in GENES}


def breed(a: Dict[str, float], b: Dict[str, float], rng: random.Random,
          rate: float = 0.35, scale: float = 0.09,
          macromutation_rate: float = 0.015) -> Dict[str, float]:
    if rng.random() < 0.55:
        child = crossover(a, b, rng)
    else:
        child = dict(a)
    return mutate(child, rng, rate=rate, scale=scale,
                  macromutation_rate=macromutation_rate)


def diversity(genomes: List[Dict[str, float]]) -> float:
    """Mean per-gene standard deviation (population diversity)."""
    if len(genomes) < 2:
        return 0.0
    total = 0.0
    for gene in GENES:
        vals = [g.get(gene, 0.0) for g in genomes]
        m = sum(vals) / len(vals)
        total += (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
    return total / len(GENES)
