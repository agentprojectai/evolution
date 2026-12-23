#!/usr/bin/env python3
"""Evolve pure-evolution graph brains (no gradient training anywhere) and
export the champion wiring as a phone brain.

  python3 scripts/run_evo_brain.py [--generations 60] [--population 72]
                                   [--vocab 96] [--seed 1]

Writes architectures/evo_brain_best.json and brains/evo_brain.json +
brains/evo_phone_brain.py (copy both files to a phone Python app to run).
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution.evo_brain import evaluate_graph, run_evolution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--population", type=int, default=72)
    ap.add_argument("--vocab", type=int, default=96)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    print(f"Evolving graph brains (pure evolution, no training): pop={args.population} "
          f"gens={args.generations} vocab={args.vocab}")
    result = run_evolution(generations=args.generations, population_size=args.population,
                           seed=args.seed, vocab_cap=args.vocab)
    for h in result["history"]:
        if h["gen"] == 1 or h["gen"] % 5 == 0 or h["gen"] == args.generations:
            print(f"  gen {h['gen']:>3}: best acc={h['best_accuracy']} mean acc={h['mean_accuracy']} "
                  f"nodes={h['best_nodes']} taps={h['best_taps']} params={h['best_params']}")
    graph = result["best_graph"]
    vocab = result["vocab"]
    print("WINNER metrics:", result["best_metrics"], "| held-out val accuracy:", result["val_accuracy"])
    print(f"Winner: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges, taps={graph['taps']}")

    arch_dir = os.path.join(ROOT, "architectures")
    brains_dir = os.path.join(ROOT, "brains")
    os.makedirs(arch_dir, exist_ok=True)
    os.makedirs(brains_dir, exist_ok=True)
    payload = {"graph": graph, "vocab": vocab, "metrics": result["best_metrics"],
               "val_accuracy": result["val_accuracy"], "history": result["history"],
               "seed": args.seed}
    with open(os.path.join(arch_dir, "evo_brain_best.json"), "w") as fh:
        json.dump(payload, fh, indent=1)
    with open(os.path.join(brains_dir, "evo_brain.json"), "w") as fh:
        json.dump(payload, fh)
    shutil.copyfile(os.path.join(ROOT, "evolution", "evo_runner_template.txt"),
                    os.path.join(brains_dir, "evo_phone_brain.py"))
    print("Wrote architectures/evo_brain_best.json, brains/evo_brain.json, brains/evo_phone_brain.py")


if __name__ == "__main__":
    main()
