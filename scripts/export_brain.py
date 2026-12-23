#!/usr/bin/env python3
"""Retrain the champion evolved brain-builder and export a phone-ready brain.

The genome in world_state.json (`brain_champion`, or the smartest organism)
decodes into a tiny embedding network; training is deterministic given that
genome, so the exported weights reproduce the champion's learning run (with
more steps).  Outputs into brains/:
  phone_brain.json  — weights + vocabulary (plain JSON, ~12k numbers)
  phone_brain.py    — dependency-free runner for a phone Python app
  README.md         — how to run it

Usage: python3 scripts/export_brain.py [--steps 2500] [--update-state]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution import genome as G
from evolution.tiny_brain import PHONE_RUNNER, train_brain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_genome(state):
    champ = state.get("brain_champion") if state else None
    if champ and champ.get("genome"):
        return champ["genome"], champ.get("org_id"), "brain_champion"
    orgs = (state or {}).get("organisms", [])
    if orgs:
        best = max(orgs, key=lambda o: G.derived(o["genome"])["intelligence"])
        return best["genome"], best["id"], "smartest organism"
    return None, None, "default"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--state", default=os.path.join(ROOT, "world", "world_state.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "brains"))
    ap.add_argument("--update-state", action="store_true",
                    help="write trained metrics back into world_state brain_champion + snapshots")
    args = ap.parse_args()

    state = None
    if os.path.exists(args.state):
        with open(args.state) as fh:
            state = json.load(fh)
    genome, org_id, source = pick_genome(state)
    if genome is None:
        print("No world state / organisms found; nothing to export.")
        return
    print(f"Exporting brain from {source} (organism #{org_id}), training {args.steps} steps...")
    brain, metrics = train_brain(genome, args.steps)
    print("metrics:", metrics)
    for prompt in ["the cat sat on", "def add(a, b): return", "for i in range("]:
        print(f"  {prompt!r} -> {brain.predict_top(prompt, 3)}")

    os.makedirs(args.out_dir, exist_ok=True)
    data = brain.to_dict()
    data["metrics"] = metrics
    data["source"] = {"org_id": org_id, "from": source, "generation": (state or {}).get("generation")}
    data["genome"] = {k: round(float(v), 4) for k, v in genome.items()}
    data["examples"] = {
        "the cat sat on": brain.predict_top("the cat sat on", 3),
        "def add(a, b): return": brain.predict_top("def add(a, b): return", 3),
        "for (int i = 0; i <": brain.predict_top("for (int i = 0; i <", 3),
    }
    with open(os.path.join(args.out_dir, "phone_brain.json"), "w") as fh:
        json.dump(data, fh)
    with open(os.path.join(args.out_dir, "phone_brain.py"), "w") as fh:
        fh.write(PHONE_RUNNER)
    print(f"Wrote {args.out_dir}/phone_brain.json and phone_brain.py")

    if args.update_state and state is not None:
        from evolution.report import write_snapshot
        state["brain_champion"] = {
            "gen": state.get("generation", 0), "org_id": org_id,
            "genome": genome, "intelligence": round(G.derived(genome)["intelligence"], 4),
            **metrics,
        }
        write_snapshot(ROOT, state)
        print("Updated world_state brain_champion + dashboard snapshots.")


if __name__ == "__main__":
    main()
