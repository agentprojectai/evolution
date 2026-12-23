"""v2 aggregator — a pure reduction, never a re-simulation.

Pools the 20 island artifacts, selects survivors globally by lifetime
fitness, merges cultures (majority-supported signals/programs win
conflicts), and breeds one migration step to reach target population
(fresh brains; culture copied from the merged pool). Writes the merged
v2 world + best frozen phone model. See V2_DESIGN.md.
"""
from __future__ import annotations
import argparse, copy, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evolution_v2.blueprint import crossover, mutate
from evolution_v2.brain import Brain
from evolution_v2.sandbox import WorldV2, merge_cultures, task_examples, PROCEDURE_TASKS, HARD_TASKS, MACHINE_TASKS, get_machine_task
from evolution_v2.phone import PhoneBrain
from evolution_v2.report import write_v2_snapshot
from evolution_v2.language_curriculum import teach_languages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="shards")
    ap.add_argument("--state", default="v2_world/state.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed + 4242)

    files = sorted(f for f in os.listdir(args.input)
                   if f.startswith("v2-shard-") and f.endswith(".json"))
    if not files:
        print(f"No v2-shard-*.json artifacts in {args.input}")
        return
    pool = {}
    cultures = []
    generation = 0
    config = {"seed": args.seed, "initial_population": 180,
              "carrying_capacity": 200, "merge_target_population": 180}
    for fn in files:
        with open(os.path.join(args.input, fn)) as fh:
            art = json.load(fh)
        generation = max(generation, int(art.get("generation", 0)))
        config.update(art.get("config") or {})
        cultures.append(art.get("culture") or {"lexicon": {}, "procedures": {}})
        for a in art.get("agents", []):
            cur = pool.get(a["id"])
            if cur is None or a.get("last_fitness", 0) > cur.get("last_fitness", 0):
                pool[a["id"]] = a
    culture = merge_cultures(cultures)
    target = int(config.get("merge_target_population", 180))
    ranked = sorted(pool.values(), key=lambda a: -float(a.get("last_fitness", 0)))
    if len(ranked) > target:
        keep_n = int(target * 0.85)
        keep = ranked[:keep_n]
        rest = ranked[keep_n:]
        rng.shuffle(rest)
        survivors = keep + rest[:target - keep_n]
    else:
        survivors = ranked

    agents = list(survivors)
    next_id = (max((a["id"] for a in agents), default=0) + 1)
    # one migration breeding step (fresh brains + pool culture, no seasons)
    while len(agents) < target and ranked:
        def tourney():
            cands = [rng.choice(ranked) for _ in range(min(4, len(ranked)))]
            return max(cands, key=lambda a: float(a.get("last_fitness", 0)))
        p1, p2 = tourney(), tourney()
        bp = mutate(crossover(p1["blueprint"], p2["blueprint"], rng), rng)
        brain = Brain(bp, seed=rng.randrange(1 << 30))
        lex = list(culture["lexicon"].items()); rng.shuffle(lex)
        for meaning, e in lex[:2]:
            brain.associate_signal(tuple(e["signal"]), meaning)
        pro = list(culture["procedures"].items()); rng.shuffle(pro)
        for name, e in pro[:1]:
            if name in PROCEDURE_TASKS or name in HARD_TASKS:
                brain.learn_procedure_from_demo(name, e["ops"], task_examples(name))
        mpro = list(culture.get("machine_procedures", {}).items()); rng.shuffle(mpro)
        for name, e in mpro[:1]:
            if name in MACHINE_TASKS:
                _ref, ex_ins, _tp = get_machine_task(name)
                _ex = [(copy.deepcopy(x), _ref(copy.deepcopy(x))) for x in ex_ins]
                brain.learn_machine_from_demo(name, e["program"], _ex)
        agents.append({"id": next_id, "lineage": p1.get("lineage", p1["id"]),
                       "parent_id": p1["id"], "energy": 45.0, "age": 0,
                       "last_fitness": 0.0, "blueprint": bp,
                       "brain": brain.freeze()})
        next_id += 1

    state = {"format": "v2-world/1", "config": config, "generation": generation,
             "next_id": next_id, "culture": culture, "history": [], "agents": agents}
    if os.path.exists(args.state):
        try:
            with open(args.state) as fh:
                state["history"] = json.load(fh).get("history", [])[-600:]
        except Exception:
            pass
    world = WorldV2.from_state(state, seed=args.seed + generation)
    os.makedirs(os.path.dirname(args.state) or ".", exist_ok=True)
    with open(args.state, "w") as fh:
        json.dump(world.to_state(), fh)
    best = world.best_agent()
    phone_path = os.path.join(os.path.dirname(args.state), "phone_model.json")
    info = {}
    if best is not None:
        teach_stats = teach_languages(best["brain"])  # freeze-lifetime only
        frozen_best = best["brain"].freeze()
        with open(phone_path, "w") as fh:
            json.dump(frozen_best, fh)
        info = PhoneBrain(frozen_best).info()
        info["language_teaching"] = teach_stats
    print(f"Merged {len(files)} shards -> gen {generation} pop={len(world.agents)} "
          f"culture_words={len(culture['lexicon'])} culture_procs={len(culture['procedures'])}")
    print(f"Best frozen phone model: {info} -> {phone_path}")
    # publish the website snapshot on the SAME page (docs/v2_data.json)
    try:
        state_dir = os.path.dirname(os.path.abspath(args.state))
        root = (os.path.dirname(state_dir) if os.path.basename(state_dir) == "v2_world"
                else state_dir)
        docs_path = os.path.join(root, "docs", "v2_data.json")
        data = write_v2_snapshot(world, docs_path)
        bm = (data.get("phone") or {}).get("benchmark") or {}
        print(f"Published {docs_path}: held-out {bm.get('tasks_passed')}/{bm.get('tasks_total')} tasks")
    except Exception as e:
        print(f"v2 docs publish skipped: {e}")
    summary_path = os.path.join(os.path.dirname(args.state) or ".", "summary.md")
    with open(summary_path, "w") as fh:
        fh.write(f"# Evolution v2 world — generation {generation}\n\n")
        fh.write(f"- pop: {len(world.agents)}\n- culture words: {len(culture['lexicon'])}\n")
        fh.write(f"- culture procedures: {len(culture['procedures'])}\n- phone model: {info}\n")


if __name__ == "__main__":
    main()
