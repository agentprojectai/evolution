"""Snapshot writing: the committed world state + dashboard data that the
GitHub Actions aggregator publishes after every run (and that GitHub Pages
can serve from /docs if Pages is enabled on the repository)."""
from __future__ import annotations
import json
import os
import shutil
from datetime import datetime, timezone
from typing import Dict, List

from . import genome as G


FRAME_ACTS = ["foraging", "pattern", "arithmetic", "maze", "coding", "fleeing", "sharing", "resting", "predator"]


def capture_frame(world) -> List[List]:
    """One season of the world as compact rows [id, x, y, act_code, stage]
    (act_code indexes FRAME_ACTS) — the replay frames the website plays."""
    frame = []
    for o in world.organisms:
        act = o.get("activity", "resting")
        code = FRAME_ACTS.index(act) if act in FRAME_ACTS else 6
        _d = G.derived(o["genome"])
        frame.append([o["id"], o["x"], o["y"], code, _d["stage"], int(round(_d["intelligence"] * 100)), int(o.get("neurons", 0)), len((o.get("neural_graph") or {}).get("nodes", []))])
    for p in getattr(world, "predators", []):
        frame.append([-p["id"], p["x"], p["y"], 8, 0, 0, 0, 0])  # negative id = predator row
    return frame


def stitch_frames(shard_outputs: List[Dict], base_generation: int, grid_size: int) -> Dict:
    """Reduce per-shard season frames into one global replay timeline
    (frame i = world state after season base_generation+i+1)."""
    n = max((len(s.get("frames", [])) for s in shard_outputs), default=0)
    frames = []
    for i in range(n):
        merged, seen = [], set()
        for s in shard_outputs:
            fr = s.get("frames", [])
            if i < len(fr):
                for row in fr[i]:
                    if row[0] not in seen:
                        seen.add(row[0])
                        merged.append(row)
        frames.append(merged)
    return {"grid": grid_size, "start_generation": base_generation, "frames": frames}


def _infer_activity(stats: Dict) -> str:
    """Fallback for snapshots saved before per-season activity tracking:
    infer the dominant activity from lifetime counters (a puzzle win
    counts as roughly three meals' worth of activity)."""
    if stats.get("code_ok", 0) > 0:
        return "coding"
    scores = {
        "foraging": stats.get("food", 0),
        "pattern": stats.get("tasks_won", 0) * 3,
        "sharing": stats.get("social", 0),
    }
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "resting"


def build_dashboard_data(state: Dict) -> Dict:
    orgs = []
    for o in state.get("organisms", []):
        d = G.derived(o["genome"])
        orgs.append({
            "id": o["id"], "lineage": o.get("lineage"), "hue": o.get("hue", 180),
            "x": o["x"], "y": o["y"], "energy": round(o["energy"], 1),
            "age": o.get("age", 0), "born_gen": o.get("born_gen", 0),
            "parent_id": o.get("parent_id"),
            "genome": {k: round(float(o["genome"].get(k, 0.0)), 4) for k in G.GENES},
            "intelligence": round(d["intelligence"], 4),
            "stage": d["stage"], "stage_name": d["stage_name"],
            "activity": o.get("activity") or _infer_activity(o.get("stats", {})),
            "neurons": int(o.get("neurons", 0)),
            "neural_nodes": len((o.get("neural_graph") or {}).get("nodes", [])),
            "stats": o.get("stats", {}),
        })
    stage_counts = [0] * 7
    for o in orgs:
        stage_counts[o["stage"]] += 1
    history = state.get("history", [])[-500:]
    summary = {}
    if orgs:
        summary = {
            "pop": len(orgs),
            "avg_intelligence": round(sum(o["intelligence"] for o in orgs) / len(orgs), 4),
            "max_intelligence": round(max(o["intelligence"] for o in orgs), 4),
            "avg_efficiency": round(sum(o["genome"]["metabolism"] for o in orgs) / len(orgs), 4),
            "avg_energy": round(sum(o["energy"] for o in orgs) / len(orgs), 1),
            "max_stage": max(o["stage"] for o in orgs),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generation": state.get("generation", 0),
        "config": state.get("config", {}),
        "organisms": orgs,
        "resources": state.get("resources", [])[:900],
        "history": history,
        "champions": state.get("champions", []),
        "predators": [{"id": p["id"], "x": p["x"], "y": p["y"]} for p in state.get("predators", [])],
        "archive_top": state.get("archive", [])[:10],
        "stage_counts": stage_counts,
        "summary": summary,
    }


def write_snapshot(root: str, state: Dict) -> Dict:
    """Write world/* + docs/* snapshots under `root`. Returns dashboard data."""
    world_dir = os.path.join(root, "world")
    docs_dir = os.path.join(root, "docs")
    os.makedirs(world_dir, exist_ok=True)
    data = build_dashboard_data(state)
    with open(os.path.join(world_dir, "world_state.json"), "w") as fh:
        json.dump(state, fh)
    with open(os.path.join(world_dir, "dashboard_data.json"), "w") as fh:
        json.dump(data, fh, indent=1)
    # GitHub Pages snapshot (only if the repo owner enables Pages on /docs)
    os.makedirs(docs_dir, exist_ok=True)
    dash_src = os.path.join(root, "dashboard")
    for name in ("index.html", "app.js", "style.css", "_headers"):
        src = os.path.join(dash_src, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(docs_dir, name))
    with open(os.path.join(docs_dir, "dashboard_data.json"), "w") as fh:
        json.dump(data, fh, indent=1)
    # Export champion programs as real .py files a human can run.
    champ_dir = os.path.join(root, "champions")
    os.makedirs(champ_dir, exist_ok=True)
    for c in data.get("champions", []):
        header = (f"# Evolved by organism #{c.get('org_id')} at generation {c.get('gen')} "
                  f"\n# task={c.get('task')} evaluations={c.get('evaluations')} "
                  f"intelligence={c.get('intelligence')}\n")
        with open(os.path.join(champ_dir, f"{c['task']}.py"), "w") as fh:
            fh.write(header)
            fh.write(c.get("code") or "")
    with open(os.path.join(world_dir, "summary.md"), "w") as fh:
        s = data["summary"]
        fh.write(f"# Evolution world — generation {data['generation']}\n\n")
        fh.write(f"- Generated: {data['generated_at']}\n")
        for k, v in s.items():
            fh.write(f"- {k}: {v}\n")
        fh.write(f"- stage distribution: {data['stage_counts']}\n")
        fh.write(f"- champion code solutions: {len(data['champions'])}\n")
        for c in data["champions"]:
            fh.write(f"  - `{c['task']}` (gen {c['gen']}, org #{c['org_id']}, "
                     f"{c['evaluations']} evaluations)\n")
    return data


def append_trace(root: str, rows: List[Dict]) -> None:
    path = os.path.join(root, "world", "history.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
