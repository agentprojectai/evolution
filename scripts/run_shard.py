#!/usr/bin/env python3
"""One GitHub-Actions VM = one island shard of the single world.

Loads the committed world state, takes its deterministic 1-of-N slice of the
population (by organism id), evolves that island independently for a whole
BLOCK of seasons in complete silence (this script makes no network calls at
all), and writes ONE shard artifact at block end.  The aggregator later
merges all 20 islands back into ONE world with a single reduction
(global selection + migration breeding) — it does not re-simulate anything.

Communication budget per VM per block: exactly 2 touches (checkout in,
artifact out).  Nothing in between.

Usage:
  python3 scripts/run_shard.py --shard 3 --shards 20 --generations 8 --out shard_results/shard-03.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution.engine import World, load_config
from evolution.report import capture_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--generations", type=int, default=40,
                    help="block size: seasons to evolve in silence before reporting back")
    ap.add_argument("--time-budget-seconds", type=int, default=0,
                    help="optional: stop the block after this many seconds (0 = fixed seasons)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--state", default="world/world_state.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config()
    base_seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    if not os.path.exists(args.state):
        genesis = World(cfg, base_seed)
        state = genesis.to_state()
        print("No world state found — using a fresh genesis state for partitioning.")
    else:
        with open(args.state) as fh:
            state = json.load(fh)

    start_gen = state.get("generation", 0)
    mine = [o for o in state.get("organisms", []) if (o["id"] % args.shards) == (args.shard % args.shards)]
    # deterministic id space per shard so children never collide across VMs
    id_offset = args.shard * 1_000_000
    mine_p = [p for p in state.get("predators", []) if (p["id"] % args.shards) == (args.shard % args.shards)]
    world = World.from_state(state, seed=base_seed + start_gen * 7919 + args.shard * 104729,
                             organisms=mine, id_offset=id_offset, predators=mine_p)
    # Scale the GLOBAL carrying capacity down to this island's slice, otherwise
    # every VM would try to grow a full 320-organism world on its own.
    import math
    world.config["carrying_capacity"] = max(12, math.ceil(cfg["carrying_capacity"] / args.shards))
    world.config["min_population_guard"] = max(6, math.ceil(cfg["min_population_guard"] / args.shards))
    world.config["predator_cap"] = max(2, math.ceil(cfg.get("predator_cap", 40) / args.shards))
    if not world.predators:  # pre-predator save: seed this island's hunters
        _gs = world.config["grid_size"]
        for _ in range(max(1, int(world.config.get("predator_cap", 2)) // 2)):
            world.predators.append(world._new_predator(world.rng.randrange(_gs), world.rng.randrange(_gs)))
    print(f"Shard {args.shard}/{args.shards}: {len(mine)} organisms, evolving {args.generations} seasons from gen {start_gen}...")
    rows, frames = [], []
    if args.time_budget_seconds and args.time_budget_seconds > 0:
        import time as _time
        _t0 = _time.time()
        while _time.time() - _t0 < args.time_budget_seconds:
            rows.append(world.run_season())
            frames.append(capture_frame(world))
    else:
        for _ in range(args.generations):
            rows.append(world.run_season())
            frames.append(capture_frame(world))
    for r in rows:
        print(f"  shard{args.shard} local-season gen~{r.get('gen')} pop={r.get('pop')} "
              f"intel={r.get('avg_intelligence')} births={r.get('births')} starved={r.get('starved')}")

    result = {
        "shard": args.shard, "shards": args.shards,
        "base_generation": start_gen, "generations_run": args.generations,
        "organisms": [{k: v for k, v in o.items() if not k.startswith("_")} for o in world.organisms],
        "history": rows, "frames": frames, "champions": world.champions,
        "archive": world.archive[:15], "next_id": world.next_id, "predators": world.predators,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh)
    print(f"Wrote {args.out}: {len(result['organisms'])} survivors, {len(result['champions'])} champion-code records.")


if __name__ == "__main__":
    main()
