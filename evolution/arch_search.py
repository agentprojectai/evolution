"""Evolutionary architecture search for tiny language models.

A population of wirings (ArchBrain configs) is evolved: each candidate is
trained for a fixed step budget on the same English/Python/C++ streams and
scored by held-out next-token accuracy with a small per-parameter penalty
(phone-friendliness).  Elites survive; offspring come from crossover +
mutation of wirings.  A fixed `window` MLP baseline always competes, so any
win is measured against the hand-designed design.  The search space is
human-provided building blocks (mixers, residual depth, widths, decay,
learning rates) — evolution discovers the *combination and sizing*, which
is the architectural-leap part that is actually being searched.
"""
from __future__ import annotations
import math
import random
from typing import Dict, List, Optional, Tuple

from .arch_brain import MIXERS, ArchBrain, crossover_arch, mutate_arch, random_arch
from .tiny_brain import prepare_data_for_params

BASELINE = {"mixer": "window", "layers": 1, "context": 4, "hidden": 24,
            "embed": 8, "decay": 0.7, "lr": 0.08, "seed": 123}


def evaluate_arch(arch: Dict, vocab, train_streams, val_streams,
                  steps: int, eval_positions: int = 350) -> Dict:
    brain = ArchBrain(vocab, arch)
    loss = brain.train(train_streams, steps)
    acc = brain.evaluate(val_streams, max_positions=eval_positions)
    params = brain.param_count()
    penalty = 0.02 * max(0.0, math.log10(max(1, params)) - 3.5)
    return {"accuracy": round(acc, 4), "loss": round(loss, 4), "params": params,
            "fitness": round(acc - penalty, 4)}


def run_search(population: int = 12, generations: int = 6, steps: int = 250,
               seed: int = 1, corpus_dir: str = None,
               eval_positions: int = 350, vocab_cap: int = 192) -> Dict:
    rng = random.Random(seed)
    vocab, train_streams, val_streams = prepare_data_for_params(
        vocab_cap, 999,
        {"english": 1.0, "python": 1.0, "cpp": 0.8}, aug_total=1.5, corpus_dir=corpus_dir)
    pop: List[Dict] = [dict(BASELINE)] + [random_arch(rng) for _ in range(population - 1)]
    cache: Dict[str, Dict] = {}

    def evaluate(arch):
        key = repr(sorted(arch.items()))
        if key not in cache:
            cache[key] = evaluate_arch(arch, vocab, train_streams, val_streams,
                                       steps, eval_positions)
        return cache[key]

    def tournament(scored):
        cands = [rng.choice(scored) for _ in range(min(3, len(scored)))]
        return max(cands, key=lambda t: t[0]["fitness"])[1]

    history: List[Dict] = []
    best_arch, best_metrics = pop[0], None
    for gen in range(generations):
        scored = [(evaluate(a), a) for a in pop]
        scored.sort(key=lambda t: -t[0]["fitness"])
        best_metrics, best_arch = scored[0]
        baseline_metrics = evaluate(BASELINE)
        history.append({
            "gen": gen + 1,
            "best_fitness": best_metrics["fitness"],
            "best_accuracy": best_metrics["accuracy"],
            "best_params": best_metrics["params"],
            "best_mixer": best_arch["mixer"],
            "best_layers": best_arch["layers"],
            "best_context": best_arch["context"],
            "best_hidden": best_arch["hidden"],
            "mean_accuracy": round(sum(m["accuracy"] for m, _ in scored) / len(scored), 4),
            "baseline_accuracy": baseline_metrics["accuracy"],
            "baseline_fitness": baseline_metrics["fitness"],
        })
        elites = [dict(a) for _, a in scored[:3]]
        new_pop = list(elites)
        while len(new_pop) < population:
            p1, p2 = tournament(scored), tournament(scored)
            child = mutate_arch(crossover_arch(p1, p2, rng), rng)
            new_pop.append(child)
        pop = new_pop
    # final champions may sit in the last bred generation: evaluate pool once more
    scored = [(evaluate(a), a) for a in pop]
    scored.sort(key=lambda t: -t[0]["fitness"])
    if scored and scored[0][0]["fitness"] > best_metrics["fitness"]:
        best_metrics, best_arch = scored[0]
    return {"best_arch": best_arch, "best_metrics": best_metrics, "history": history,
            "vocab": vocab, "train_streams": train_streams, "val_streams": val_streams,
            "baseline_metrics": evaluate(BASELINE)}


def train_final(arch: Dict, data: Dict, steps: int, eval_positions: int = 600) -> Tuple[ArchBrain, Dict]:
    brain = ArchBrain(data["vocab"], arch)
    loss = brain.train(data["train_streams"], steps)
    acc = brain.evaluate(data["val_streams"], max_positions=eval_positions)
    return brain, {"accuracy": round(acc, 4), "loss": round(loss, 4),
                   "steps": int(steps), "params": brain.param_count(),
                   "vocab_size": len(data["vocab"])}
