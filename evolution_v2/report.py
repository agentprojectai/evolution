"""v2 snapshot for the (same) website: docs/v2_data.json.

Polled by dashboard/app.js alongside the v1 snapshot. Contains population,
blueprint-trait averages, culture contents, history, and the best frozen
phone model's size + held-out benchmark — everything needed to watch v2
evolution on the same page without a second site.
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from typing import Dict

from .benchmark import evaluate_phone
from .phone import PhoneBrain


def build_v2_dashboard(world) -> Dict:
    agents = world.agents or []
    best = world.best_agent()
    phone = None
    if best is not None:
        pb = PhoneBrain(best["brain"].freeze())
        info = pb.info()
        info["benchmark"] = evaluate_phone(pb)
        info["agent_id"] = best["id"]
        phone = info
    last = (world.history[-1] if world.history else {})

    def avg(fn, default=0.0):
        return round(sum(fn(a) for a in agents) / len(agents), 4) if agents else default

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "format": "v2-dashboard/1",
        "generation": world.generation,
        "pop": len(agents),
        "config": {k: world.config.get(k) for k in
                   ("seed", "initial_population", "carrying_capacity",
                    "merge_target_population")},
        "summary": {
            "avg_neurons": avg(lambda a: a["brain"].neurons),
            "avg_max_neurons_bp": avg(lambda a: a["blueprint"]["max_neurons"]),
            "avg_learn_rate": avg(lambda a: a["blueprint"]["learn_rate"]),
            "avg_pattern_context": avg(lambda a: a["blueprint"]["pattern_context"]),
            "avg_generalizer": avg(lambda a: a["blueprint"]["numeric_generalizer"]),
            "avg_plasticity": avg(lambda a: a["blueprint"]["plasticity"]),
            "avg_social": avg(lambda a: a["blueprint"]["social"]),
            "avg_procedure_steps": avg(lambda a: a["blueprint"]["procedure_steps"]),
            "avg_energy": avg(lambda a: a["energy"]),
            "wins_last_season": int(last.get("wins", 0)),
            "culture_words": len(world.culture["lexicon"]),
            "culture_procedures": len(world.culture["procedures"]),
            "culture_machine_programs": len(world.culture.get("machine_procedures", {})),
        },
        "culture": {
            "lexicon_supports": {m: int(e.get("support", 0))
                                 for m, e in world.culture["lexicon"].items()},
            "procedures": {n: {"ops": e.get("ops", []),
                               "support": int(e.get("support", 0))}
                           for n, e in world.culture["procedures"].items()},
            "machine_procedures": {n: {"program": e.get("program", []),
                                       "support": int(e.get("support", 0))}
                                   for n, e in world.culture.get("machine_procedures", {}).items()},
        },
        "phone": phone,
        "best_blueprint": dict(best["blueprint"]) if best is not None else None,
        "history": world.history[-300:],
    }


def write_v2_snapshot(world, path: str) -> Dict:
    data = build_v2_dashboard(world)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
    return data
