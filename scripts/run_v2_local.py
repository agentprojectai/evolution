"""Run the v2 world locally and optionally freeze/export a phone model.

Examples:
  python3 scripts/run_v2_local.py --reset --generations 20
  python3 scripts/run_v2_local.py --generations 5 --export phone_model.json
State lives in v2_world/state.json (v1 world/ is never touched).
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evolution_v2.sandbox import WorldV2
from evolution_v2.phone import PhoneBrain
from evolution_v2.report import write_v2_snapshot
from evolution_v2.language_curriculum import teach_languages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--population", type=int, default=160)
    ap.add_argument("--capacity", type=int, default=200)
    ap.add_argument("--state", default="v2_world/state.json")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--export", default="")
    ap.add_argument("--publish-docs", action="store_true", help="also write docs/v2_data.json for the website")
    ap.add_argument("--docs", default="docs/v2_data.json")
    args = ap.parse_args()

    cfg = {"seed": args.seed, "initial_population": args.population,
           "carrying_capacity": args.capacity,
           "merge_target_population": args.capacity}
    if not args.reset and os.path.exists(args.state):
        with open(args.state) as fh:
            world = WorldV2.from_state(json.load(fh), seed=args.seed + 999)
        world.config.update(cfg)
        world.config["seed"] = args.seed
    else:
        world = WorldV2(cfg, seed=args.seed)

    rows = world.run_generations(args.generations)
    for r in rows:
        print(f"gen {r.get('gen')} pop={r.get('pop')} wins={r.get('wins')} "
              f"avg_neurons={r.get('avg_neurons')} "
              f"bp_max={r.get('avg_max_neurons_bp')} "
              f"learn={r.get('avg_learn_rate')} ctx={r.get('avg_pattern_context')} "
              f"gen={r.get('avg_generalizer')} culture_words={r.get('culture_words')} "
              f"culture_procs={r.get('culture_procedures')}")

    os.makedirs(os.path.dirname(args.state) or ".", exist_ok=True)
    with open(args.state, "w") as fh:
        json.dump(world.to_state(), fh)
    print(f"Saved gen {world.generation} pop={len(world.agents)} -> {args.state}")
    if args.export:
        best = world.best_agent()
        if best is None:
            print("No agent to export.")
            return
        teach_stats = teach_languages(best["brain"])  # freeze-lifetime only
        print(f"  language teaching at freeze: {teach_stats}")
        frozen = best["brain"].freeze()
        with open(args.export, "w") as fh:
            json.dump(frozen, fh)
        phone = PhoneBrain(frozen)
        print(f"Frozen agent #{best['id']} -> {args.export}  {phone.info()}")
        demo_inputs = {"word_count": "fresh unseen words here",
                       "count_vowels": "education", "shout": "quiet now",
                       "initials": "green blue", "longest_word": "tiny enormous cat",
                       "total_values": {"new": 10, "job": 7}, "key_count": {"a": 1, "b": 2}}
        for name in sorted(phone.procedures)[:3]:
            x = demo_inputs.get(name, [3, -1, 4, 0, 2])
            v, steps, ok = phone.run_procedure(name, x)
            print(f"  phone demo {name}({x!r}) = {v} (steps={steps}, ok={ok})")

    if args.publish_docs:
        data = write_v2_snapshot(world, args.docs)
        ph = data.get("phone") or {}
        bm = ph.get("benchmark") or {}
        print(f"Published {args.docs}: gen {data['generation']} pop {data['pop']} "
              f"culture {data['summary']['culture_words']} words / "
              f"{data['summary']['culture_procedures']} procedures; phone "
              f"{ph.get('size_bytes')}B held-out {bm.get('tasks_passed')}/{bm.get('tasks_total')} tasks")



if __name__ == "__main__":
    main()
