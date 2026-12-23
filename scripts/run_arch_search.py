#!/usr/bin/env python3
"""Evolve tiny-LM architectures, then export the winner as a phone brain.

Usage:
  python3 scripts/run_arch_search.py [--generations 7] [--population 14]
                                     [--steps 300] [--final-steps 5000] [--seed 1]

Writes architectures/best_architecture.json and, after retraining the winner
for `final-steps`, brains/arch_brain.json + brains/arch_phone_brain.py.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution.arch_brain import ArchBrain
from evolution.arch_search import run_search, train_final

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=7)
    ap.add_argument("--population", type=int, default=14)
    ap.add_argument("--steps", type=int, default=300, help="training steps per candidate evaluation")
    ap.add_argument("--final-steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    print(f"Architecture search: pop={args.population} gens={args.generations} steps/eval={args.steps}")
    result = run_search(population=args.population, generations=args.generations,
                        steps=args.steps, seed=args.seed)
    for h in result["history"]:
        print(f"  gen {h['gen']}: best {h['best_mixer']}xL{h['best_layers']} ctx{h['best_context']} "
              f"acc={h['best_accuracy']} fit={h['best_fitness']} (baseline window acc={h['baseline_accuracy']})")
    best_arch = result["best_arch"]
    print("WINNER:", best_arch)
    print("search metrics:", result["best_metrics"], "| baseline:", result["baseline_metrics"])

    arch_dir = os.path.join(ROOT, "architectures")
    brains_dir = os.path.join(ROOT, "brains")
    os.makedirs(arch_dir, exist_ok=True)
    os.makedirs(brains_dir, exist_ok=True)
    with open(os.path.join(arch_dir, "best_architecture.json"), "w") as fh:
        json.dump({"arch": best_arch, "search_metrics": result["best_metrics"],
                   "baseline_metrics": result["baseline_metrics"],
                   "history": result["history"], "seed": args.seed}, fh, indent=1)

    print(f"Retraining winner for {args.final_steps} steps...")
    brain, metrics = train_final(best_arch, result, args.final_steps)
    print("final metrics:", metrics)
    for prompt in ["the cat sat on", "def add(a, b): return", "for i in range("]:
        print(f"  {prompt!r} -> {brain.predict_top(prompt, 3)}")
    data = brain.to_dict()
    data["metrics"] = metrics
    data["architecture"] = best_arch
    data["examples"] = {p: brain.predict_top(p, 3) for p in
                        ["the cat sat on", "def add(a, b): return", "for i in range("]}
    with open(os.path.join(brains_dir, "arch_brain.json"), "w") as fh:
        json.dump(data, fh)
    shutil.copyfile(os.path.join(ROOT, "evolution", "arch_runner_template.txt"),
                    os.path.join(brains_dir, "arch_phone_brain.py"))
    print("Wrote architectures/best_architecture.json, brains/arch_brain.json, brains/arch_phone_brain.py")


if __name__ == "__main__":
    main()
