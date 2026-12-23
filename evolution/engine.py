"""The living world: spatial foraging + a paid cognitive economy + selection.

One *season* (historically called a generation in the logs) is:

  1. climate chooses which pressures dominate (drought punishes inefficiency,
     toxin blooms punish weak perception, hidden gardens punish no memory,
     task festivals pay for thinking),
  2. organisms forage on a grid — movement behaviour is a real function of
     perception / memory / learning / planning genes,
  3. organisms can sell cognitive work to the environment (sequence
     prediction, arithmetic, maze planning, and at high stages code writing).
     Work pays energy; thinking itself costs energy per internal step,
  4. energy <= 0 is death.  Survivors with surplus energy reproduce with
     mutation + recombination.  The population is culled to carrying
     capacity by a fitness score in which intelligence carries an explicit
     premium (the task economy is deliberately intelligence-hungry).

Nothing here calls an LLM.  The simulation is pure Python, fast enough to run
hundreds of seasons locally and — split into 20 island shards — in parallel
on GitHub Actions.
"""
from __future__ import annotations
import copy
import json
import math
import random
from typing import Dict, List, Optional

from . import genome as G
from .code_solver import TASK_LEVEL, TASK_NAMES, attempt_code_task, unlock_level
from .evo_brain import (evaluate_graph, graft_brain, graph_params, inherit_graph,
                        make_proto_graph, prepare_symbol_data)
from .tasks import (curriculum_tier, make_arithmetic_task, make_maze,
                    make_sequence_task, sequence_score, solve_arithmetic,
                    solve_maze, solve_sequence)

DEFAULT_CONFIG = {
    "seed": 42, "grid_size": 48, "initial_population": 220,
    "carrying_capacity": 320, "merge_target_population": 290,
    "ticks_per_season": 28, "initial_energy": 100.0,
    "reproduction_threshold": 118.0, "mutation_rate": 0.35,
    "mutation_scale": 0.09, "macromutation_rate": 0.015, "crossover_rate": 0.55,
    "intelligence_premium": 35.0, "basal_cost": 0.72, "move_cost": 0.045,
    "think_cost_per_step": 0.12, "perception_cost": 0.012,
    "food_value_min": 5.0, "food_value_max": 11.0, "rich_food_value": 18.0,
    "toxin_damage": 16.0, "sequence_reward": 22.0, "arithmetic_reward": 18.0,
    "maze_reward": 28.0, "code_reward": 95.0, "code_partial_reward": 8.0,
    "code_eval_cost": 0.014, "brain_reward": 90.0, "brain_steps_base": 70,
    "brain_steps_scale": 1.0, "brain_eval_cost": 0.03, "brain_vocab_cap": 96,
    "evo_op_cost": 0.00035, "max_age_base": 9, "min_population_guard": 70,
    "climates": ["plenty", "hidden_gardens", "toxin_bloom", "drought",
                 "task_festival", "winter", "hidden_gardens", "task_festival"],
}


def load_config(path: str = "world_config.json") -> Dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(path) as fh:
            cfg.update(json.load(fh))
    except FileNotFoundError:
        pass
    return cfg


def fresh_stats() -> Dict:
    return {"food": 0, "rewards": 0.0, "spent": 0.0, "tasks_tried": 0,
            "tasks_won": 0, "code_tried": 0, "code_ok": 0, "social": 0}


class World:
    def __init__(self, config: Dict, seed: int, organisms: Optional[List[Dict]] = None,
                 generation: int = 0, next_id: int = 1,
                 archive: Optional[List[Dict]] = None,
                 champions: Optional[List[Dict]] = None,
                 id_offset: int = 0, brain_champion: Optional[Dict] = None,
                 brain_graph_champion: Optional[Dict] = None):
        self.config = config
        self.rng = random.Random(seed)
        self.generation = generation
        self.next_id = next_id + id_offset
        self.id_offset = id_offset
        self.archive = archive or []
        self.champions = champions or []
        self.brain_champion = brain_champion
        self.brain_graph_champion = brain_graph_champion
        self.resources: List[Dict] = []
        self.history: List[Dict] = []
        self.last_climate = "plenty"
        self._init_symbol_data()
        if organisms is None:
            self.organisms = [self._newborn(self.rng.randrange(config["grid_size"]),
                                            self.rng.randrange(config["grid_size"]),
                                            G.initial_genome(self.rng),
                                            founder=True)
                              for _ in range(config["initial_population"])]
            for i, org in enumerate(self.organisms):
                org["id"] = i + 1
                org["lineage"] = i + 1
                org["age"] = self.rng.randrange(0, 3)
            self.next_id = config["initial_population"] + 1 + id_offset
        else:
            self.organisms = copy.deepcopy(organisms)

    def _init_symbol_data(self):
        """Environment symbol streams every brain graph is evaluated on."""
        try:
            vocab, eval_chunks, val_chunks = prepare_symbol_data(
                vocab_cap=int(self.config.get("brain_vocab_cap", 96)), seed=999,
                chunks_per_stream=3)
        except Exception:
            vocab, eval_chunks, val_chunks = ["<bos>", "<unk>"], [], []
        self.symbol_vocab = vocab
        self.symbol_eval_chunks = eval_chunks
        self.symbol_val_chunks = val_chunks

    # ------------------------------------------------------------------ util
    def _newborn(self, x, y, genome_dict, parent=None, founder=False) -> Dict:
        _vsize = max(2, len(getattr(self, "symbol_vocab", []) or []))
        if parent and parent.get("brain_graph"):
            brain_graph = inherit_graph(parent["brain_graph"], self.rng, _vsize)
        else:
            brain_graph = make_proto_graph(self.rng, _vsize)
        return {
            "id": self.next_id if not founder else 0,
            "lineage": parent["lineage"] if parent else 0,
            "hue": (parent["hue"] + self.rng.uniform(-18, 18)) % 360 if parent else self.rng.uniform(0, 360),
            "x": int(x), "y": int(y),
            "energy": float(self.config["initial_energy"] if founder else 34.0),
            "age": 0, "born_gen": self.generation,
            "genome": dict(genome_dict),
            "memory": copy.deepcopy(parent["memory"][:1]) if parent and parent["genome"].get("language", 0) > 0.3 else [],
            "heading": [self.rng.randint(-1, 1), self.rng.randint(-1, 1)],
            "stats": fresh_stats(),
            "parent_id": parent["id"] if parent else None,
            "brain_graph": brain_graph,
        }

    def fitness(self, org: Dict) -> float:
        """Selection score for THIS season: energy flow (gain) dominates, so a
        rich-but-now-useless hoarder cannot out-compete a currently productive
        organism merely by accumulated stock.  Intelligence carries an explicit
        premium (the task economy pays for cognition), scaled by efficiency."""
        g = org["genome"]
        intel = G.derived(g)["intelligence"]
        gain = org["energy"] - org.get("_energy_start", org["energy"])
        org["_season_gain"] = gain
        return (80.0 + gain * 1.2 + min(org["energy"], 220.0) * 0.20
                + self.config["intelligence_premium"] * intel * (0.45 + 0.55 * g.get("metabolism", 0))
                + 12.0 * org["stats"].get("code_ok", 0))

    # --------------------------------------------------------------- resources
    def _spawn_resources(self, climate: str) -> None:
        cfg, rng, size = self.config, self.rng, self.config["grid_size"]
        n = len(self.organisms)
        factors = {"plenty": 2.3, "hidden_gardens": 1.7, "toxin_bloom": 2.0,
                   "drought": 1.2, "task_festival": 1.8, "winter": 1.5}
        count = int(n * factors.get(climate, 2.0))
        toxin_frac = {"toxin_bloom": 0.30, "plenty": 0.08, "winter": 0.16}.get(climate, 0.13)
        self.resources = []
        rich_centres = [(rng.randrange(size), rng.randrange(size)) for _ in range(max(2, n // 45))]
        for _ in range(count):
            if rng.random() < 0.30:  # clustered rich patch ('hidden garden')
                cx, cy = rng.choice(rich_centres)
                x = min(size - 1, max(0, cx + rng.randint(-3, 3)))
                y = min(size - 1, max(0, cy + rng.randint(-3, 3)))
                val = rng.uniform(cfg["food_value_min"] * 1.6, cfg["rich_food_value"])
                kind = "rich"
            else:
                x, y = rng.randrange(size), rng.randrange(size)
                val = rng.uniform(cfg["food_value_min"], cfg["food_value_max"])
                kind = "food"
            if rng.random() < toxin_frac:
                kind, val = "toxin", cfg["toxin_damage"]
            self.resources.append({"x": x, "y": y, "kind": kind, "value": round(float(val), 2), "gone": False})

    # --------------------------------------------------------------- foraging
    def _forage(self, climate: str) -> Dict:
        cfg, rng, size = self.config, self.rng, self.config["grid_size"]
        self._spawn_resources(climate)
        bucket_size = 6
        deaths = 0
        for tick in range(cfg["ticks_per_season"]):
            # spatial buckets rebuilt each tick (positions changed)
            rbuckets: Dict[tuple, List[Dict]] = {}
            for r in self.resources:
                if not r["gone"]:
                    rbuckets.setdefault((r["x"] // bucket_size, r["y"] // bucket_size), []).append(r)
            obuckets: Dict[tuple, List[Dict]] = {}
            for o in self.organisms:
                if o["energy"] > 0:
                    obuckets.setdefault((o["x"] // bucket_size, o["y"] // bucket_size), []).append(o)

            for org in self.organisms:
                if org["energy"] <= 0:
                    continue
                g = org["genome"]
                d = org.get("_d") or G.derived(g)
                radius = d["perception_radius"]
                # ----- sense
                seen = []
                bx0, bx1 = int((org["x"] - radius) // bucket_size), int((org["x"] + radius) // bucket_size)
                by0, by1 = int((org["y"] - radius) // bucket_size), int((org["y"] + radius) // bucket_size)
                for bx in range(bx0, bx1 + 1):
                    for by in range(by0, by1 + 1):
                        for r in rbuckets.get((bx, by), []):
                            if r["gone"]:
                                continue
                            dist = abs(r["x"] - org["x"]) + abs(r["y"] - org["y"])
                            if dist <= radius:
                                seen.append((r, dist))
                # ----- perceive (toxins are identified only if perception grew)
                def perceived_value(r):
                    if r["kind"] == "toxin":
                        return -20.0 if rng.random() < g["perception"] else r["value"] * 0.8
                    return r["value"]
                # ----- memory ageing: stale entries fade (faster if learning is low)
                if org["memory"]:
                    aged = []
                    for m in org["memory"]:
                        while len(m) < 4: m.append(0)
                        m[3] += 1
                        if m[3] <= 45: aged.append(m)
                    org["memory"] = aged
                # ----- memory update (bounded by memory gene)
                slots = d["memory_slots"]
                if slots > 0 and seen:
                    mem = org["memory"]
                    for r, _dist in seen[:3]:
                        entry = [r["x"], r["y"], perceived_value(r), 0]
                        mem[:] = [m for m in mem if abs(m[0] - entry[0]) + abs(m[1] - entry[1]) > 2]
                        mem.append(entry)
                    mem.sort(key=lambda m: -m[2])
                    del mem[slots:]
                target = None
                best_seen = None
                for r, dist in seen:
                    pv = perceived_value(r)
                    score = pv - dist * 0.35
                    if best_seen is None or score > best_seen[0]:
                        best_seen = (score, r)
                if best_seen and best_seen[0] > 0:
                    target = (best_seen[1]["x"], best_seen[1]["y"])
                elif org["memory"]:
                    mx, my, mv = org["memory"][0][:3]
                    if mv > 0:
                        target = (mx, my)
                # ----- social sharing: neighbours swap one memory (costs energy)
                if g.get("sociality", 0) > 0.25 and tick % 4 == 0 and org["memory"]:
                    for o in obuckets.get((org["x"] // bucket_size, org["y"] // bucket_size), []):
                        if o is org or o["energy"] <= 0:
                            continue
                        if abs(o["x"] - org["x"]) + abs(o["y"] - org["y"]) <= 3:
                            entry = max(org["memory"], key=lambda m: m[2]) if g.get("language", 0) > 0.35 else rng.choice(org["memory"])
                            o["memory"].append(list(entry))
                            cap = G.derived(o["genome"])["memory_slots"]
                            if cap > 0:
                                del o["memory"][max(1, cap):]
                            else:
                                o["memory"] = []
                            org["energy"] -= 0.12 * d["cost_factor"]
                            org["stats"]["social"] += 1
                            o["stats"]["social"] += 1
                            # social brain grafting: neighbours can copy a fragment
                            # of each other's wiring (language/sociality gated, costs energy)
                            if (org.get("brain_graph") and o["genome"].get("sociality", 0) > 0.2
                                    and rng.random() < 0.35 * g.get("language", 0) * o["genome"].get("sociality", 0)):
                                if not o.get("brain_graph"):
                                    o["brain_graph"] = make_proto_graph(rng, max(2, len(self.symbol_vocab)))
                                o["brain_graph"] = graft_brain(o["brain_graph"], org["brain_graph"], rng,
                                                              max(2, len(self.symbol_vocab)))
                                org["energy"] -= 1.2 * d["cost_factor"]
                                o["energy"] -= 0.8 * G.derived(o["genome"])["cost_factor"]
                                org["stats"]["brain_shared"] = org["stats"].get("brain_shared", 0) + 1
                                o["stats"]["brain_received"] = o["stats"].get("brain_received", 0) + 1
                            break
                # standing on a remembered spot with nothing there? forget it.
                if target is not None and target == (org["x"], org["y"]):
                    here = [r for r in rbuckets.get((org["x"] // bucket_size, org["y"] // bucket_size), [])
                            if not r["gone"] and r["x"] == org["x"] and r["y"] == org["y"]]
                    if not here:
                        org["memory"] = [m for m in org["memory"] if (m[0], m[1]) != target]
                        target = None
                # ----- move (planning depth = lookahead avoiding known toxins)
                if target is not None:
                    best_move, best_score = (org["x"], org["y"]), -1e18
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nx = min(size - 1, max(0, org["x"] + dx))
                            ny = min(size - 1, max(0, org["y"] + dy))
                            s = -(abs(nx - target[0]) + abs(ny - target[1])) * 2.0
                            s += rng.uniform(0, 0.3 * g.get("curiosity", 0))
                            if d["planning_depth"] >= 1:
                                # avoid stepping on an identified toxin cell
                                for r in rbuckets.get((nx // bucket_size, ny // bucket_size), []):
                                    if not r["gone"] and r["x"] == nx and r["y"] == ny and r["kind"] == "toxin" and g["perception"] > 0.3:
                                        s -= 8.0
                            if s > best_score:
                                best_score, best_move = s, (nx, ny)
                    org["heading"] = [best_move[0] - org["x"], best_move[1] - org["y"]]
                    org["x"], org["y"] = best_move
                else:
                    if rng.random() < (1.0 - g.get("learning", 0) * 0.7) * 0.5:
                        org["heading"] = [rng.randint(-1, 1), rng.randint(-1, 1)]
                    nx = org["x"] + org["heading"][0]
                    ny = org["y"] + org["heading"][1]
                    if not (0 <= nx < size and 0 <= ny < size):
                        org["heading"] = [-org["heading"][0], -org["heading"][1]]
                        nx, ny = org["x"] + org["heading"][0], org["y"] + org["heading"][1]
                    org["x"] = min(size - 1, max(0, nx))
                    org["y"] = min(size - 1, max(0, ny))
                # ----- eat what is underfoot
                for r in rbuckets.get((org["x"] // bucket_size, org["y"] // bucket_size), []):
                    if r["gone"] or r["x"] != org["x"] or r["y"] != org["y"]:
                        continue
                    r["gone"] = True
                    if r["kind"] == "toxin":
                        identified = rng.random() < g["perception"] * 1.4
                        if identified:
                            org["energy"] -= 1.0  # noticed, spat it out
                        else:
                            dmg = r["value"] * (1.15 - g.get("robustness", 0) * 0.7)
                            org["energy"] -= dmg
                            org["stats"]["spent"] += dmg * 0.2
                    else:
                        org["energy"] += r["value"]
                        org["stats"]["food"] += 1
                        org["stats"]["rewards"] += r["value"]
                    break
                # ----- bills: basal + brain + sensing.  THESE kill the wasteful.
                brain = (0.55 + d["intelligence"] * 1.35)
                cost = (cfg["basal_cost"] * d["cost_factor"] * brain
                        + radius * cfg["perception_cost"] * d["cost_factor"]
                        + cfg["move_cost"] * d["cost_factor"])
                org["energy"] -= cost
                org["stats"]["spent"] += cost
                if org["energy"] <= 0:
                    deaths += 1
            # forget far memories slowly (learning organisms refresh them)
            if tick % 7 == 6:
                for org in self.organisms:
                    if org["memory"] and org["genome"].get("learning", 0) < 0.15:
                        org["memory"] = org["memory"][:-1]
        self.resources = [r for r in self.resources if not r["gone"]]
        return {"starved": deaths}

    # --------------------------------------------------------------- lab work
    def _labour(self) -> Dict:
        cfg, rng = self.config, self.rng
        alive = [o for o in self.organisms if o["energy"] > 0]
        if not alive:
            return {"tasks_won": 0, "code_tried": 0, "code_ok": 0}
        avg_intel = sum(G.derived(o["genome"])["intelligence"] for o in alive) / len(alive)
        tier = curriculum_tier(avg_intel)
        tasks_won = code_tried = code_ok = 0

        for org in alive:
            g = org["genome"]
            d = G.derived(g)
            cf = d["cost_factor"] * (1.0 - 0.25 * g.get("tool_use", 0))
            # sequence prediction market
            if org["energy"] > 8:
                task = make_sequence_task(rng, avg_intel)
                pred, steps = solve_sequence(task["shown"], g, rng)
                score = sequence_score(pred, task["answer"])
                reward = cfg["sequence_reward"] * max(0.0, score - 0.20) / 0.80 * (0.75 + 0.22 * tier)  # pay for skill above baseline
                cost = steps * cfg["think_cost_per_step"] * cf
                org["energy"] += reward - cost
                org["stats"]["rewards"] += reward
                org["stats"]["spent"] += cost
                org["stats"]["tasks_tried"] += 1
                if score > 0.75:
                    org["stats"]["tasks_won"] += 1
                    tasks_won += 1
            # arithmetic market (needs some planning to be worth entering)
            if tier >= 1 and org["energy"] > 8 and g.get("planning", 0) > 0.05:
                task = make_arithmetic_task(rng, avg_intel)
                got, steps = solve_arithmetic(task, g)
                score = 1.0 if got == task["answer"] else 0.25
                reward = cfg["arithmetic_reward"] * score * (0.8 + 0.2 * tier)
                cost = steps * cfg["think_cost_per_step"] * cf * 1.4
                org["energy"] += reward - cost
                org["stats"]["rewards"] += reward
                org["stats"]["spent"] += cost
                org["stats"]["tasks_tried"] += 1
                if score == 1.0:
                    org["stats"]["tasks_won"] += 1
                    tasks_won += 1
            # maze planning market
            if tier >= 1 and org["energy"] > 10 and (self.generation % 2 == 0 or g.get("planning", 0) > 0.3):
                maze = make_maze(rng, size=9)
                score, steps = solve_maze(maze, g)
                reward = cfg["maze_reward"] * score
                cost = steps * cfg["think_cost_per_step"] * cf * 0.55
                org["energy"] += reward - cost
                org["stats"]["rewards"] += reward
                org["stats"]["spent"] += cost
                org["stats"]["tasks_tried"] += 1
                if score >= 0.99:
                    org["stats"]["tasks_won"] += 1
                    tasks_won += 1

        # code-writing market: only surplus-rich, cognitively eligible orgs try,
        # and only the best few per season (compute is genuinely limited).
        eligible = [o for o in alive
                    if o["energy"] > 45 and unlock_level(o["genome"]) >= 1
                    and G.derived(o["genome"])["stage"] >= 3]
        eligible.sort(key=lambda o: (o["genome"]["code"] + o["genome"]["abstraction"]
                                     + o["genome"]["language"]), reverse=True)
        solved_tasks = {c["task"] for c in self.champions if c.get("ok", True)}
        for org in eligible[:8]:
            g = org["genome"]
            level = unlock_level(g)
            open_tasks = [t for t in TASK_NAMES if TASK_LEVEL[t] <= level]
            fresh = [t for t in open_tasks if t not in solved_tasks]
            task_name = rng.choice(fresh if fresh and rng.random() < 0.8 else open_tasks)
            result = attempt_code_task(g, task_name, rng)
            code_tried += 1
            org["stats"]["code_tried"] += 1
            cost = result["evaluations"] * cfg.get("code_eval_cost", 0.014) * G.derived(g)["cost_factor"] / (0.75 + g.get("tool_use", 0))
            org["energy"] -= cost
            org["stats"]["spent"] += cost
            if result["ok"]:
                reward = cfg["code_reward"] * (0.85 + 0.4 * g.get("metabolism", 0))
                org["energy"] += reward
                org["stats"]["rewards"] += reward
                org["stats"]["code_ok"] += 1
                code_ok += 1
                record = {"gen": self.generation + 1, "org_id": org["id"],
                          "task": task_name, "code": result["code"],
                          "evaluations": result["evaluations"], "level": level,
                          "intelligence": round(G.derived(g)["intelligence"], 4),
                          "metabolism": round(g.get("metabolism", 0), 4), "ok": True}
                existing = [c for c in self.champions if c["task"] == task_name]
                if not existing or result["evaluations"] < existing[0]["evaluations"]:
                    self.champions = [c for c in self.champions if c["task"] != task_name]
                    self.champions.append(record)
            elif org["energy"] > 20:
                org["energy"] += cfg["code_partial_reward"] * result.get("visible_score", 0)
            if org["energy"] <= 0:
                break
        return {"tasks_won": tasks_won, "code_tried": code_tried, "code_ok": code_ok,
                "tier": tier, "avg_intel_before_labour": avg_intel}

    # ------------------------------------------------- symbol (tiny brain) market
    def _symbol_market(self) -> Dict:
        """Evolved-graph brains are EVALUATED, never trained.  Forward-pass
        accuracy on symbol streams pays energy; compute (edges executed)
        costs energy.  Graph structure changes only at reproduction, via
        inherit_graph mutations in _newborn — pure evolution, no backprop."""
        cfg = self.config
        alive = [o for o in self.organisms if o["energy"] > 50
                 and G.derived(o["genome"])["stage"] >= 2]
        alive.sort(key=lambda o: (o["genome"].get("language", 0) + o["genome"].get("code", 0)
                                  + o["genome"].get("abstraction", 0)), reverse=True)
        V = max(2, len(getattr(self, "symbol_vocab", []) or []))
        evaluated = 0
        best_acc = 0.0
        for org in alive[:3]:
            if not org.get("brain_graph"):
                org["brain_graph"] = make_proto_graph(self.rng, V)
            graph = org["brain_graph"]
            acc, ops = evaluate_graph(graph, self.symbol_eval_chunks, V)
            g = org["genome"]
            d = G.derived(g)
            cost = ops * cfg.get("evo_op_cost", 0.00035) * d["cost_factor"] / (0.75 + g.get("tool_use", 0))
            reward = cfg.get("brain_reward", 90.0) * acc
            org["energy"] += reward - cost
            org["stats"]["spent"] = org["stats"].get("spent", 0.0) + cost
            org["stats"]["rewards"] = org["stats"].get("rewards", 0.0) + reward
            org["stats"]["brain_evaluated"] = org["stats"].get("brain_evaluated", 0) + 1
            evaluated += 1
            best_acc = max(best_acc, acc)
            record = {"gen": self.generation + 1, "org_id": org["id"],
                      "genome": dict(g), "intelligence": round(d["intelligence"], 4),
                      "accuracy": round(acc, 4), "accuracy_before": 0.0, "loss": 0.0,
                      "steps": 0, "vocab_size": V, "params": graph_params(graph),
                      "nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
                      "taps": list(graph["taps"]), "graph": copy.deepcopy(graph)}
            if self.brain_graph_champion is None or acc > self.brain_graph_champion.get("accuracy", -1):
                self.brain_graph_champion = record
        return {"brain_trained": evaluated, "brain_best_accuracy_ppm": int(best_acc * 10000)}

    # ------------------------------------------------------- death & breeding
    def _select_and_breed(self) -> Dict:
        cfg, rng = self.config, self.rng
        survivors = [o for o in self.organisms if o["energy"] > 0]
        for o in survivors:
            o["energy"] = min(o["energy"], 230.0)  # bodies cannot hoard forever
            o["_season_gain"] = o["energy"] - o.get("_energy_start", o["energy"])
        starved = len(self.organisms) - len(survivors)
        culled = 0
        capacity = cfg["carrying_capacity"]
        # Guaranteed generational turnover: reserve ~28% of the carrying
        # capacity for this season's offspring, so breeding never stalls at
        # capacity (a full world must still replace its weakest members).
        births_target = int(capacity * 0.28)
        adult_slots = max(8, capacity - births_target)
        if len(survivors) > adult_slots:
            ranked_all = sorted(survivors, key=lambda o: -self.fitness(o))
            keep_top = ranked_all[:int(adult_slots * 0.82)]
            rest = ranked_all[int(adult_slots * 0.82):]
            rng.shuffle(rest)
            survivors = keep_top + rest[:adult_slots - len(keep_top)]
            culled = len(ranked_all) - len(survivors)
        # archive the best genomes ever seen (diversity reservoir / re-seeding)
        ranked = sorted(survivors, key=lambda o: -self.fitness(o))
        for o in ranked[:4]:
            entry = {"gen": self.generation + 1, "org_id": o["id"],
                     "genome": dict(o["genome"]), "fitness": round(self.fitness(o), 2),
                     "intelligence": round(G.derived(o["genome"])["intelligence"], 4)}
            self.archive.append(entry)
        self.archive.sort(key=lambda e: -(e["intelligence"] + e["genome"].get("metabolism", 0) * 0.4))
        self.archive = self.archive[:60]

        def tournament(pool):
            cands = [rng.choice(pool) for _ in range(min(4, len(pool)))]
            return max(cands, key=lambda o: self.fitness(o))

        births = 0
        children: List[Dict] = []
        size = cfg["grid_size"]
        # Reproduction needs a genuine energy surplus — but in a lean season
        # the threshold adapts down to the population's 60th energy percentile
        # so the fittest still replace the culled (and nobody breeds on credit:
        # a parent must still be able to pay the 26-energy cost and stay alive).
        energies_sorted = sorted(o["energy"] for o in survivors)
        adaptive_threshold = cfg["reproduction_threshold"]
        if energies_sorted:
            p60 = energies_sorted[int(len(energies_sorted) * 0.60)]
            adaptive_threshold = min(adaptive_threshold, max(55.0, p60))
        ranked_parents = sorted(survivors, key=lambda o: -self.fitness(o))
        for parent in ranked_parents:
            if births >= births_target:
                break
            if parent["energy"] < adaptive_threshold:
                continue
            if rng.random() > 0.45 + parent["genome"].get("fertility", 0) * 0.8:
                continue
            if parent["energy"] - 26.0 < 8.0:
                continue
            partner = tournament(survivors)
            child_genome = G.breed(parent["genome"], partner["genome"], rng,
                                   rate=cfg["mutation_rate"], scale=cfg["mutation_scale"],
                                   macromutation_rate=cfg["macromutation_rate"])
            parent["energy"] -= 26.0
            idx = self.next_id
            self.next_id += 1
            child = self._newborn(
                min(size - 1, max(0, parent["x"] + rng.randint(-2, 2))),
                min(size - 1, max(0, parent["y"] + rng.randint(-2, 2))),
                child_genome, parent=parent)
            child["id"] = idx
            if parent["energy"] > 175 and rng.random() < 0.3 and births + 1 < births_target:
                idx2 = self.next_id; self.next_id += 1
                twin = self._newborn(child["x"], child["y"],
                                     G.mutate(child_genome, rng, rate=cfg["mutation_rate"], scale=cfg["mutation_scale"]),
                                     parent=parent)
                twin["id"] = idx2
                parent["energy"] -= 22.0
                children.append(twin)
                births += 1
            children.append(child)
            births += 1

        # ageing
        aged_out = 0
        still = []
        for o in survivors:
            o["age"] += 1
            max_age = cfg["max_age_base"] + o["genome"].get("robustness", 0) * 8
            if o["age"] > max_age:  # senescence applies to rich and poor alike
                aged_out += 1
                continue
            still.append(o)
        survivors = still + children

        # extinction guard: re-seed from archive (like a refugium population)
        if len(survivors) < cfg["min_population_guard"] and self.archive:
            need = cfg["min_population_guard"] - len(survivors)
            for entry in self.archive[:need]:
                idx = self.next_id; self.next_id += 1
                kid = self._newborn(rng.randrange(size), rng.randrange(size),
                                    G.mutate(entry["genome"], rng, rate=0.5, scale=0.12))
                kid["id"] = idx
                kid["energy"] = float(cfg["initial_energy"])
                survivors.append(kid)
                births += 1
        self.organisms = survivors
        for o in self.organisms:
            o.pop("_d", None)
        return {"births": births, "starved": starved, "culled": culled, "aged_out": aged_out}

    # ------------------------------------------------------------------ season
    def run_season(self) -> Dict:
        climate = self.rng.choice(self.config["climates"])
        self.last_climate = climate
        for o in self.organisms:
            o["energy"] = min(o["energy"], 230.0)
            o["_energy_start"] = o["energy"]
            o["_d"] = G.derived(o["genome"])
        forage = self._forage(climate)
        labour = self._labour()
        symbol = self._symbol_market() if (self.generation + 1) % 5 == 0 else {"brain_trained": 0, "brain_best_accuracy_ppm": 0}
        demo = self._select_and_breed()
        self.generation += 1
        row = self.stats_row(climate, {**forage, **labour, **symbol, **demo})
        self.history.append(row)
        return row

    def run_generations(self, n: int) -> List[Dict]:
        return [self.run_season() for _ in range(n)]

    def stats_row(self, climate: str, extra: Dict) -> Dict:
        orgs = self.organisms
        if not orgs:
            return {"gen": self.generation, "pop": 0, "climate": climate, **extra}
        di = [G.derived(o["genome"]) for o in orgs]
        stage_counts = [0] * 7
        for d in di:
            stage_counts[d["stage"]] += 1
        avg = lambda key: sum(d[key] for d in di) / len(di)  # noqa: E731
        return {
            "gen": self.generation, "pop": len(orgs), "climate": climate,
            "avg_energy": round(sum(o["energy"] for o in orgs) / len(orgs), 2),
            "avg_intelligence": round(avg("intelligence"), 4),
            "max_intelligence": round(max(d["intelligence"] for d in di), 4),
            "avg_efficiency": round(sum(o["genome"].get("metabolism", 0) for o in orgs) / len(orgs), 4),
            "avg_planning": round(sum(o["genome"].get("planning", 0) for o in orgs) / len(orgs), 4),
            "avg_code_gene": round(sum(o["genome"].get("code", 0) for o in orgs) / len(orgs), 4),
            "max_stage": max(d["stage"] for d in di),
            "stage_counts": stage_counts,
            "diversity": round(G.diversity([o["genome"] for o in orgs]), 4),
            "code_passed_total": sum(o["stats"].get("code_ok", 0) for o in orgs),
            **{k: int(v) if isinstance(v, (int, float)) and k not in ("tier", "avg_intel_before_labour") else v
               for k, v in extra.items() if k != "avg_intel_before_labour"},
        }

    # ------------------------------------------------------------- serialise
    def to_state(self) -> Dict:
        orgs = []
        for o in self.organisms:
            c = {k: copy.deepcopy(v) for k, v in o.items() if not k.startswith("_")}
            d = G.derived(c["genome"])
            c["intelligence"] = round(d["intelligence"], 4)
            c["stage"] = d["stage"]
            orgs.append(c)
        return {"version": 1, "seed": self.config.get("seed", 42),
                "generation": self.generation, "next_id": self.next_id,
                "config": self.config, "organisms": orgs,
                "resources": [r for r in self.resources if not r.get("gone")],
                "archive": self.archive, "champions": self.champions,
                "brain_champion": self.brain_champion,
                "brain_graph_champion": self.brain_graph_champion,
                "history": self.history[-600:]}

    @classmethod
    def from_state(cls, state: Dict, seed: Optional[int] = None,
                   organisms: Optional[List[Dict]] = None, id_offset: int = 0) -> "World":
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(state.get("config") or {})
        w = cls.__new__(cls)
        w.config = cfg
        w.rng = random.Random(seed if seed is not None else cfg.get("seed", 42) + state.get("generation", 0))
        w.generation = state.get("generation", 0)
        w.next_id = state.get("next_id", 1) + id_offset
        w.id_offset = id_offset
        w.archive = copy.deepcopy(state.get("archive", []))
        w.champions = copy.deepcopy(state.get("champions", []))
        w.brain_champion = copy.deepcopy(state.get("brain_champion"))
        w.brain_graph_champion = copy.deepcopy(state.get("brain_graph_champion"))
        w.resources = copy.deepcopy(state.get("resources", []))
        w.history = copy.deepcopy(state.get("history", []))
        w.last_climate = "plenty"
        w.organisms = copy.deepcopy(organisms if organisms is not None else state.get("organisms", []))
        w._init_symbol_data()
        return w


def initial_state(config: Dict) -> Dict:
    return World(config, int(config.get("seed", 42))).to_state()
