"""One v2 island VM: silent block, one artifact (20-VM acceleration).

Takes a deterministic strided slice of the v2 population, evolves it in
total silence for the whole block, uploads ONE JSON artifact. No contact
with the aggregator until the block ends — see V2_DESIGN.md.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evolution_v2.sandbox import WorldV2, initial_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--state", default="v2_world/state.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if os.path.exists(args.state):
        with open(args.state) as fh:
            state = json.load(fh)
    else:
        state = initial_state({"seed": args.seed, "initial_population": 180,
                               "carrying_capacity": 200,
                               "merge_target_population": 180})
    agents = state.get("agents", [])
    island = agents[args.shard::args.shards]  # strided: mixed slice per VM
    if not island:
        island = agents[:8]
    world = WorldV2.from_state(state, seed=args.seed + args.shard * 7919 + state.get("generation", 0),
                               agents=island)
    world.config["carrying_capacity"] = max(8, len(island))
    world.next_id = max(a["id"] for a in island) + 1 + args.shard * 10_000_000

    rows = world.run_generations(args.generations)
    out = {"shard": args.shard, "shards": args.shards,
           "generation": world.generation, "config": world.config,
           "culture": world.culture, "history_tail": rows[-3:],
           "agents": world.to_state()["agents"]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"shard {args.shard}: gen {world.generation} pop={len(world.agents)} "
          f"culture_words={len(world.culture['lexicon'])} -> {args.out}")


if __name__ == "__main__":
    main()
