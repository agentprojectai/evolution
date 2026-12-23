#!/usr/bin/env python3
"""Aggregator = REDUCE step: merge the 20 island shards back into ONE world.

This job never simulates seasons (that already happened, in parallel and in
silence, on the 20 shard VMs).  It only pools the uploaded artifacts, applies
global selection, breeds one migration generation, and writes the state.

Pool every survivor, run global selection (fitness = energy + intelligence
premium × efficiency, with a diversity reserve), breed a migration generation
mixing islands, renumber the parallel seasons into a single global timeline,
deduplicate champion code, and write the new committed world state.

Usage:
  python3 scripts/merge_shards.py --input shards/ --state world/world_state.json
"""
import argparse, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolution import genome as G
from evolution.engine import World, load_config
from evolution.report import append_trace, stitch_frames, write_snapshot
from evolution.neuron_brain import mutate_graph, proto_graph


def weighted_mean(rows, key, weight_key="pop"):
    num = sum((r.get(key) or 0) * (r.get(weight_key) or 0) for r in rows)
    den = sum((r.get(weight_key) or 0) for r in rows)
    return round(num / den, 4) if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="shards")
    ap.add_argument("--state", default="world/world_state.json")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    base_seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    rng = random.Random(base_seed * 31 + 7)

    if os.path.exists(args.state):
        with open(args.state) as fh:
            base = json.load(fh)
    else:
        base = World(cfg, base_seed).to_state()

    files = sorted(glob.glob(os.path.join(args.input, "**", "*.json"), recursive=True))
    shards = []
    for path in files:
        try:
            with open(path) as fh:
                d = json.load(fh)
            if "organisms" in d and "shard" in d:
                shards.append(d)
        except Exception as exc:
            print(f"skip {path}: {exc}")
    if not shards:
        print("No shard artifacts found — nothing to merge (local test?).")
        return
    print(f"Merging {len(shards)} shards from generation {base.get('generation', 0)}...")

    pool, seen_ids = [], set()
    champions_by_task = {}
    archive = list(base.get("archive", []))
    max_gens = 0
    for s in shards:
        max_gens = max(max_gens, len(s.get("history", [])))
        for o in s.get("organisms", []):
            if o["id"] not in seen_ids:
                seen_ids.add(o["id"])
                pool.append(o)
        for c in s.get("champions", []):
            cur = champions_by_task.get(c["task"])
            if cur is None or c.get("evaluations", 1e18) < cur.get("evaluations", 1e18):
                champions_by_task[c["task"]] = c
        archive.extend(s.get("archive", []))
    # keep base champions unless a shard found a cheaper solution
    for c in base.get("champions", []):
        champions_by_task.setdefault(c["task"], c)

    world = World.from_state(base, seed=base_seed)
    fitness = lambda o: world.fitness(o)  # noqa: E731
    pool.sort(key=lambda o: -fitness(o))
    capacity = cfg["carrying_capacity"]
    # Reserve the last slots of the target population for migration babies
    # bred below from parents of *different* islands.
    target_pop = min(cfg.get("merge_target_population", 290), capacity)
    adult_slots = max(20, target_pop - 45)
    keep_top = pool[:int(adult_slots * 0.82)]
    rest = pool[int(adult_slots * 0.82):]
    rng.shuffle(rest)
    survivors = keep_top + rest[:max(0, adult_slots - len(keep_top))]

    # Migration breeding: restore target population by mixing islands.
    target = target_pop
    next_id = max([o["id"] for o in pool], default=0) + 1
    size = cfg["grid_size"]
    def tournament(pool_):
        cands = [rng.choice(pool_) for _ in range(min(4, len(pool_)))]
        return max(cands, key=lambda o: fitness(o))
    children = []
    guard = 0
    while len(survivors) + len(children) < target and survivors and guard < target * 4:
        guard += 1
        p1, p2 = tournament(survivors), tournament(survivors)
        baby_genome = G.breed(p1["genome"], p2["genome"], rng,
                              rate=cfg["mutation_rate"], scale=cfg["mutation_scale"],
                              macromutation_rate=cfg["macromutation_rate"])
        baby = {
            "id": next_id, "lineage": p1.get("lineage", p1["id"]),
            "hue": (p1.get("hue", 180) + rng.uniform(-20, 20)) % 360,
            "x": min(size - 1, max(0, p1["x"] + rng.randint(-3, 3))),
            "y": min(size - 1, max(0, p1["y"] + rng.randint(-3, 3))),
            "energy": 42.0, "age": 0, "born_gen": base.get("generation", 0) + max_gens,
            "genome": baby_genome, "memory": [], "heading": [rng.randint(-1, 1), rng.randint(-1, 1)],
            "stats": {"food": 0, "rewards": 0.0, "spent": 0.0, "tasks_tried": 0,
                      "tasks_won": 0, "code_tried": 0, "code_ok": 0, "code_rejected": 0, "code_overfit": 0, "social": 0},
            "parent_id": p1["id"],
            "activity": "resting",
            "neurons": max(4, round(4 + baby_genome.get("memory", 0) * 18 + baby_genome.get("learning", 0) * 14 + baby_genome.get("abstraction", 0) * 10)),
            "neural_graph": (mutate_graph(p1["neural_graph"], rng) if p1.get("neural_graph") else proto_graph()),
            "last_wins": 0,
        }
        next_id += 1
        children.append(baby)
    survivors = survivors + children
    print(f"Pooled {len(pool)} -> kept+diversity {len(keep_top)+max(0,adult_slots-len(keep_top))} "
          f"+ migration babies {len(children)} = {len(survivors)}")

    # Collapse the parallel island timelines into one global timeline.
    new_generation = base.get("generation", 0) + max_gens
    merged_rows = []
    for i in range(max_gens):
        rows_i = [s["history"][i] for s in shards if len(s.get("history", [])) > i]
        if not rows_i:
            continue
        stage_counts = [sum((r.get("stage_counts") or [0]*7)[j] for r in rows_i) for j in range(7)]
        merged_rows.append({
            "gen": base.get("generation", 0) + i + 1,
            "pop": sum(r.get("pop", 0) for r in rows_i),
            "climate": rows_i[0].get("climate", "merged-islands"),
            "avg_intelligence": weighted_mean(rows_i, "avg_intelligence"),
            "max_intelligence": max((r.get("max_intelligence") or 0) for r in rows_i),
            "avg_efficiency": weighted_mean(rows_i, "avg_efficiency"),
            "avg_energy": weighted_mean(rows_i, "avg_energy"),
            "avg_planning": weighted_mean(rows_i, "avg_planning"),
            "avg_code_gene": weighted_mean(rows_i, "avg_code_gene"),
            "max_stage": max((r.get("max_stage") or 0) for r in rows_i),
            "stage_counts": stage_counts,
            "births": sum(r.get("births", 0) for r in rows_i),
            "starved": sum(r.get("starved", 0) for r in rows_i),
            "culled": sum(r.get("culled", 0) for r in rows_i),
            "code_tried": sum(r.get("code_tried", 0) for r in rows_i),
            "code_ok": sum(r.get("code_ok", 0) for r in rows_i),
            "tasks_won": sum(r.get("tasks_won", 0) for r in rows_i),
            "merged_shards": len(rows_i),
        })

    pred_pool, _seen_pred = [], set()
    for _s in shards:
        for _p in _s.get("predators", []):
            if _p["id"] not in _seen_pred:
                _seen_pred.add(_p["id"])
                pred_pool.append(_p)
    _pcap = int(cfg.get("predator_cap", 40))
    if len(pred_pool) > _pcap:
        pred_pool.sort(key=lambda p: -p.get("energy", 0))
        pred_pool = pred_pool[:_pcap]
    archive.sort(key=lambda e: -(e.get("intelligence", 0) + e.get("genome", {}).get("metabolism", 0) * 0.4))
    state = dict(base)
    state.update({"generation": new_generation, "next_id": next_id + 5_000_000,
                  "organisms": survivors, "archive": archive[:60],
                  "champions": sorted(champions_by_task.values(), key=lambda c: c["gen"]),
                  "config": cfg, "resources": [],
                  "predators": pred_pool,
                  "pred_next_id": max([p["id"] for p in pred_pool] + [int(base.get("pred_next_id", 1)), 20_000_000]) + 1})
    state["history"] = (base.get("history", []) + merged_rows)[-600:]

    data = write_snapshot(".", state)
    frames_payload = stitch_frames(shards, base.get("generation", 0), cfg["grid_size"])
    for dest in ("world/frames.json", "docs/frames.json"):
        with open(dest, "w") as fh:
            json.dump(frames_payload, fh)
    print(f"Replay frames: {len(frames_payload['frames'])} seasons -> world/frames.json + docs/frames.json")
    append_trace(".", merged_rows)
    s = data["summary"]
    print(f"Global generation {new_generation}: pop={s.get('pop')} avg_intel={s.get('avg_intelligence')} "
          f"max_intel={s.get('max_intelligence')} avg_eff={s.get('avg_efficiency')} max_stage={s.get('max_stage')}")
    print(f"Champion code solutions: {len(state['champions'])}")
    for c in state["champions"]:
        print(f"  {c['task']}: {c['code'].splitlines()[1].strip() if c.get('code') else ''}")


if __name__ == "__main__":
    main()
