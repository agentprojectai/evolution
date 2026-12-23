#!/usr/bin/env python3
"""Run the world locally (single VM) and persist snapshots.

Usage:
  python3 scripts/run_local.py --generations 60
  python3 scripts/run_local.py --generations 200 --reset --seed 7
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution.engine import World, load_config
from evolution.report import write_snapshot, append_trace
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--population", type=int, default=None)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--state", default="world/world_state.json")
    args = ap.parse_args()

    cfg = load_config()
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.population is not None:
        cfg["initial_population"] = args.population

    state_path = args.state
    if args.reset or not os.path.exists(state_path):
        world = World(cfg, int(cfg["seed"]), id_offset=0)
        hist_path = os.path.join(os.path.dirname(state_path), "history.jsonl")
        if os.path.exists(hist_path) and args.reset:
            os.remove(hist_path)
        print(f"Genesis: {len(world.organisms)} pure single cells, zero intelligence.")
    else:
        with open(state_path) as fh:
            state = json.load(fh)
        world = World.from_state(state, seed=int(cfg["seed"]) + state.get("generation", 0))
        print(f"Resuming at generation {world.generation} with {len(world.organisms)} organisms.")

    rows = world.run_generations(args.generations)
    state = world.to_state()
    write_snapshot(".", state)
    append_trace(".", rows)
    for r in rows[::max(1, len(rows) // 12 or 1)]:
        print(f"gen {r.get('gen'):>4}  pop={r.get('pop'):>3}  intel={r.get('avg_intelligence', 0):.3f}"
              f" (max {r.get('max_intelligence', 0):.3f})  eff={r.get('avg_efficiency', 0):.3f}"
              f"  stage_max={r.get('max_stage')}  births={r.get('births')}  starved={r.get('starved')}")
    last = rows[-1] if rows else {}
    print(f"\nDone. Generation {world.generation}: pop={len(world.organisms)} "
          f"avg_intel={last.get('avg_intelligence')} max_stage={last.get('max_stage')} "
          f"champion_code_solutions={len(world.champions)}")
    for c in world.champions:
        print(f"  CODE {c['task']} by org #{c['org_id']}: {c['code'].splitlines()[1].strip()}")


if __name__ == "__main__":
    main()
