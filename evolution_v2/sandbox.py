"""Layer 3 habitat — ONE shared sandbox of many interacting agents.

Agents see pattern streams, hear each other's invented signals, practise
tool procedures, copy from a shared culture pool, and pay energy for every
activation and neuron of upkeep. Selection acts on BLUEPRINTS only (plus
cultural inheritance at birth — learned memories are copied socially,
never written into genes).

A season:
  1. culture learning  — copy words/procedures from the shared pool
  2. pattern episodes  — observe a sequence, predict the next token
  3. communication     — sender encodes an event, receiver decodes/acts,
                         outcome teaches the receiver the mapping
  4. procedure episodes — execute a known program on a test input, or
                         practise (trial-and-error) to learn one
  5. upkeep + pruning  — neurons cost energy; idle brains prune
  6. selection+breeding — fittest blueprints breed (fresh-brain children,
                         who may inherit culture, not memories, from parents)

Pure Python/stdlib so a 20-VM shard block runs anywhere.
"""
from __future__ import annotations
import copy
import random
from typing import Dict, List, Optional

from .blueprint import cost_factor, crossover, initial_blueprint, mutate, with_defaults
from .brain import Brain

MEANINGS = ["food", "danger", "water", "shelter", "tool", "friend"]

# Tool-procedure tasks: environment jobs with reference answers. Agents see
# only (input, expected) examples during practice; reward needs a fresh
# test input — memorising examples does not pay.
PROCEDURE_TASKS = {
    "sum_list": lambda xs: sum(xs),
    "count_even": lambda xs: sum(1 for x in xs if x % 2 == 0),
    "count_pos": lambda xs: sum(1 for x in xs if x > 0),
    "positive_sum": lambda xs: sum(x for x in xs if x > 0),
    "sum_squares": lambda xs: sum(x * x for x in xs),
    "sum_abs": lambda xs: sum(abs(x) for x in xs),
    "double_positive": lambda xs: 2 * sum(x for x in xs if x > 0),
    "len_list": lambda xs: len(xs),
}
_EXAMPLE_INPUTS = [[], [5], [1, 2, 3, 4], [-3, -1, 0, 2, 7], [4, 4, 4],
                   [10, -2, 3, -8, 0, 6], [7, -7, 7, -7]]


def task_examples(name: str):
    ref, ex_inputs, _tests = get_task(name)
    return [(copy.deepcopy(x), ref(copy.deepcopy(x))) for x in ex_inputs]

# Harder tool tasks beyond integer lists: text and dict jobs, still just
# learned sequences of the same tool operations. Examples are practice
# material; reward needs a fresh test input from the tests pool.
HARD_TASKS = {
    "word_count": {"ref": lambda s: len(str(s).split()),
                   "examples": ["hello world", "one", "", "a b c d"],
                   "tests": ["fresh unseen words here", "solo", "x y"]},
    "count_vowels": {"ref": lambda s: sum(1 for c in str(s) if c in "aeiouAEIOU"),
                     "examples": ["hello", "sky", "aeiou", "rhythm"],
                     "tests": ["education", "xyz", "queueing"]},
    "shout": {"ref": lambda s: str(s).upper(),
              "examples": ["hi there", "Go home", "mixED Case"],
              "tests": ["brand new sentence", "quiet"]},
    "initials": {"ref": lambda s: [w[0] for w in str(s).split() if w],
                 "examples": ["red fox runs", "one two", ""],
                 "tests": ["green blue yellow", "solo"]},
    "longest_word": {"ref": lambda s: max([len(w) for w in str(s).split()], default=0),
                     "examples": ["a bb ccc", "hello world", "x", "enormous tiny cat"],
                     "tests": ["tiny enormous cat", "short"]},
    "total_values": {"ref": lambda d: sum(dict(d).values()),
                     "examples": [{"a": 1, "b": 2}, {"x": 5}, {}, {"k": 3, "m": 4}],
                     "tests": [{"new": 10, "job": 7}, {"only": 1}]},
    "key_count": {"ref": lambda d: len(dict(d)),
                  "examples": [{"a": 1, "b": 2}, {"x": 5}, {}],
                  "tests": [{"n1": 0, "n2": 0, "n3": 0}]},
}

# Broken artifacts presented in bug-fix episodes (starting points with a bug,
# like code a user hands the agent). Fixing them is lifetime practice seeded
# from the broken program — see Brain.repair_procedure.
BROKEN_PROCEDURES = {
    "positive_sum": ["sum"],
    "sum_squares": ["map_sq"],
    "count_even": ["filter_even"],
    "double_positive": ["filter_pos", "sum"],
    "word_count": ["split_words"],
    "total_values": ["values"],
    "initials": ["split_words", "map_len"],
    "longest_word": ["split_words"],
}


# Jobs for the agents' inner computer: write a machine program, the
# machine runs it for real, faults burn energy (see machine.py).
MACHINE_TASKS = {
    "machine_double": {"ref": lambda x: 2 * x, "examples": [3, -4, 0, 7],
                       "tests": [11, -100, 42]},
    "machine_sum": {"ref": lambda xs: sum(xs), "examples": _EXAMPLE_INPUTS[:4],
                    "tests": _EXAMPLE_INPUTS[4:]},
    "machine_positive_sum": {"ref": lambda xs: sum(x for x in xs if x > 0),
                             "examples": _EXAMPLE_INPUTS[:4],
                             "tests": _EXAMPLE_INPUTS[4:]},
    "machine_word_count": {"ref": lambda s: len(str(s).split()),
                           "examples": ["hello world", "one", ""],
                           "tests": ["fresh unseen words here", "solo"]},
    "machine_shout": {"ref": lambda s: str(s).upper(),
                      "examples": ["hi there", "Go"],
                      "tests": ["brand new", "quiet"]},
    "machine_total": {"ref": lambda d: sum(dict(d).values()),
                      "examples": [{"a": 1, "b": 2}, {"x": 5}, {}],
                      "tests": [{"new": 10, "job": 7}]},
}


def get_machine_task(name):
    spec = MACHINE_TASKS[name]
    return spec["ref"], spec["examples"], spec["tests"]


def get_task(name):
    """(reference, example_inputs, held-out test_inputs) for any task bank."""
    if name in PROCEDURE_TASKS:
        return PROCEDURE_TASKS[name], _EXAMPLE_INPUTS[:4], _EXAMPLE_INPUTS[4:]
    spec = HARD_TASKS[name]
    return spec["ref"], spec["examples"], spec["tests"]



def make_pattern_episode(rng: random.Random):
    kind = rng.choice(["repeat", "repeat", "arith", "alt_diff"])
    if kind == "repeat":
        base = [rng.randint(0, 5) for _ in range(rng.randint(3, 5))]
        seq = (base * 5)[:14]
    elif kind == "arith":
        a, d = rng.randint(-20, 20), rng.randint(-5, 5)
        seq = [a + d * i for i in range(12)]
    else:
        a, d1, d2 = rng.randint(-10, 10), rng.randint(1, 6), rng.randint(-6, 0)
        seq = [a]
        for i in range(11):
            seq.append(seq[-1] + (d1 if i % 2 == 0 else d2))
    return seq[:-1], seq[-1]


def merge_cultures(cultures: List[Dict]) -> Dict:
    """Pure reduction of culture pools: majority-supported signal/program
    wins conflicts. Used by the shard aggregator (no re-simulation)."""
    lex: Dict[str, Dict] = {}
    for c in cultures:
        for meaning, e in (c.get("lexicon") or {}).items():
            cur = lex.get(meaning)
            sup = int(e.get("support", 1))
            if cur is None or sup > cur["support"]:
                lex[meaning] = {"signal": list(e["signal"]), "support": sup}
            else:
                cur["support"] += sup
    pro: Dict[str, Dict] = {}
    for c in cultures:
        for name, e in (c.get("procedures") or {}).items():
            cur = pro.get(name)
            sup = int(e.get("support", 1))
            if cur is None or sup > cur["support"]:
                pro[name] = {"ops": list(e["ops"]), "support": sup}
            else:
                cur["support"] += sup
    mpro: Dict[str, Dict] = {}
    for c in cultures:
        for name, e in (c.get("machine_procedures") or {}).items():
            cur = mpro.get(name)
            sup = int(e.get("support", 1))
            if cur is None or sup > cur["support"]:
                mpro[name] = {"program": [list(i) for i in e.get("program", [])],
                              "support": sup}
            else:
                cur["support"] += sup
    return {"lexicon": lex, "procedures": pro, "machine_procedures": mpro}


DEFAULT_CONFIG = {
    "seed": 42, "initial_population": 160, "carrying_capacity": 200,
    "merge_target_population": 180, "initial_energy": 100.0,
}


class WorldV2:
    def __init__(self, config: Dict, seed: int = 42, agents=None,
                 generation: int = 0, next_id: int = 1, culture=None,
                 history=None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.rng = random.Random(seed)
        self.generation = generation
        self.next_id = next_id
        self.culture = culture or {"lexicon": {}, "procedures": {}, "machine_procedures": {}}
        self.culture.setdefault("machine_procedures", {})
        self.history = history or []
        if agents is None:
            self.agents = [self._new_agent(initial_blueprint(self.rng))
                           for _ in range(int(self.config["initial_population"]))]
            self.next_id = len(self.agents) + 1
        else:
            self.agents = copy.deepcopy(agents)

    # ------------------------------------------------------------- agents
    def _new_agent(self, blueprint, parent_id=None, energy: float = 45.0,
                   lineage: int = 0) -> Dict:
        aid = self.next_id
        self.next_id += 1
        return {"id": aid, "lineage": lineage or aid, "parent_id": parent_id,
                "blueprint": with_defaults(blueprint),
                "brain": Brain(blueprint, seed=self.rng.randrange(1 << 30)),
                "energy": float(energy), "age": 0, "last_fitness": 0.0,
                "wins": 0}

    def _charge(self, agent: Dict, activations: float) -> None:
        cost = activations * 0.02 * cost_factor(agent["blueprint"])
        agent["energy"] -= cost

    # ------------------------------------------------------------- culture
    def _contribute(self, agent: Dict) -> None:
        brain: Brain = agent["brain"]
        for meaning, sig in brain.meaning_to_signal.items():
            e = self.culture["lexicon"].setdefault(
                meaning, {"signal": list(sig), "support": 0})
            if list(sig) == e["signal"]:
                e["support"] += 1
        for name, ops in brain.procedures.items():
            e = self.culture["procedures"].setdefault(
                name, {"ops": list(ops), "support": 0})
            if list(ops) == e["ops"]:
                e["support"] += 1
        for name, prog in brain.machine_programs.items():
            e = self.culture["machine_procedures"].setdefault(
                name, {"program": [list(i) for i in prog], "support": 0})
            if [list(i) for i in prog] == e["program"]:
                e["support"] += 1

    def _learn_from_culture(self, agent: Dict, max_words: int = 2,
                            max_procs: int = 1) -> None:
        brain: Brain = agent["brain"]
        bp = agent["blueprint"]
        lex = list(self.culture["lexicon"].items())
        self.rng.shuffle(lex)
        got = 0
        for meaning, e in lex:
            if got >= max_words:
                break
            if self.rng.random() < float(bp["social"]):
                brain.associate_signal(tuple(e["signal"]), meaning)
                got += 1
        pro = list(self.culture["procedures"].items())
        self.rng.shuffle(pro)
        gotp = 0
        for name, e in pro:
            if gotp >= max_procs:
                break
            if (name in PROCEDURE_TASKS or name in HARD_TASKS) and self.rng.random() < float(bp["social"]):
                if brain.learn_procedure_from_demo(name, e["ops"], task_examples(name)):
                    gotp += 1
        mpro = list(self.culture["machine_procedures"].items())
        self.rng.shuffle(mpro)
        for name, e in mpro[:1]:
            if name in MACHINE_TASKS and self.rng.random() < float(bp["social"]):
                _ref, ex_ins, _tp = get_machine_task(name)
                mex = [(copy.deepcopy(x), _ref(copy.deepcopy(x))) for x in ex_ins]
                brain.learn_machine_from_demo(name, e["program"], mex)

    # -------------------------------------------------------------- season
    def run_season(self) -> Dict:
        rng = self.rng
        alive = [a for a in self.agents if a["energy"] > 0]
        if not alive:
            alive = self.agents
            for a in alive:
                a["energy"] = 60.0
        start = {a["id"]: a["energy"] for a in alive}
        wins = 0

        # 1) cultural learning from the shared pool
        for a in alive:
            self._learn_from_culture(a)

        # 2) pattern episodes: observe, then predict (held-out next token)
        for a in alive:
            shown, answer = make_pattern_episode(rng)
            brain: Brain = a["brain"]
            self._charge(a, brain.observe_sequence(shown))
            pred, expert, _ = brain.predict_next(shown)
            brain.note_result(expert, pred == answer)
            self._charge(a, 1)
            if pred == answer:
                a["energy"] += 10.0
                a["wins"] += 1
                wins += 1

        # 3) communication: invented signals between agents in one world
        events = max(10, len(alive) // 6)
        for _ in range(events):
            if len(alive) < 2:
                break
            sender, receiver = rng.sample(alive, 2)
            meaning = rng.choice(MEANINGS)
            sb: Brain = sender["brain"]
            rb: Brain = receiver["brain"]
            sig = sb.encode(meaning)
            if sig is None:
                sig = sb.learn_from_event(meaning)  # first naming
            decoded = rb.decode(sig)
            acted = decoded if decoded is not None else rng.choice(MEANINGS)
            if acted == meaning:
                receiver["energy"] += 7.0
                receiver["wins"] += 1
                wins += 1
                if rng.random() < float(sender["blueprint"]["social"]):
                    sender["energy"] += 1.0
            # the outcome is revealed: the receiver can learn the mapping
            if rng.random() < float(receiver["blueprint"]["learn_rate"]):
                rb.associate_signal(sig, meaning)
            self._charge(sender, 1)
            self._charge(receiver, 1)

        # 4) procedure episodes: execute/practise tool programs, plus
        #    bug-fix episodes (repair a broken artifact from examples)
        for a in alive:
            if a["energy"] < 40 or rng.random() > 0.35:
                continue
            brain: Brain = a["brain"]
            a["wins"] = a.get("wins", 0)
            if rng.random() < 0.30:
                # --- bug-fix episode ---
                name = rng.choice(sorted(BROKEN_PROCEDURES))
                ref, ex_inputs, test_pool = get_task(name)
                examples = [(copy.deepcopy(x), ref(copy.deepcopy(x))) for x in ex_inputs]
                test_x = copy.deepcopy(rng.choice(test_pool))
                expected = ref(copy.deepcopy(test_x))
                before = brain.activations
                if brain.repair_procedure(name, BROKEN_PROCEDURES[name], examples):
                    self._charge(a, max(0, brain.activations - before))
                    v, steps, ok = brain.execute_procedure(name, test_x)
                    self._charge(a, steps)
                    if ok and v == expected:
                        a["energy"] += 14.0; a["wins"] += 1; wins += 1
                else:
                    self._charge(a, max(0, brain.activations - before))
                continue
            # --- normal execute/practise episode (list bank or hard bank) ---
            if rng.random() < 0.25:
                name = rng.choice(sorted(HARD_TASKS))
            else:
                name = rng.choice(sorted(PROCEDURE_TASKS))
            ref, ex_inputs, test_pool = get_task(name)
            examples = [(copy.deepcopy(x), ref(copy.deepcopy(x))) for x in ex_inputs]
            if name in PROCEDURE_TASKS:
                test_x = [rng.randint(-9, 9) for _ in range(rng.randint(1, 7))]
            else:
                test_x = copy.deepcopy(rng.choice(test_pool))
            expected = ref(copy.deepcopy(test_x))
            known = name in brain.procedures
            if not known and rng.random() < float(a["blueprint"]["social"]):
                e = self.culture["procedures"].get(name)
                if e and brain.learn_procedure_from_demo(name, e["ops"], examples):
                    known = True
            if known:
                v, steps, ok = brain.execute_procedure(name, test_x)
                self._charge(a, steps)
                if ok and v == expected:
                    a["energy"] += 14.0; a["wins"] += 1; wins += 1
            else:
                before = brain.activations
                if brain.learn_procedure(name, examples):
                    self._charge(a, max(0, brain.activations - before))
                    v, steps, ok = brain.execute_procedure(name, test_x)
                    self._charge(a, steps)
                    if ok and v == expected:
                        a["energy"] += 14.0; a["wins"] += 1; wins += 1
                else:
                    self._charge(a, max(0, brain.activations - before))

        # 4b) machine episodes: program the inner computer, real feedback.
        # A fault on a REAL job burns energy — a reflex cost, not a lesson:
        # the machine rejected the program and the agent pays for it.
        machine_faults = 0
        machine_wins = 0
        for a in alive:
            if a["energy"] < 40 or rng.random() > 0.25:
                continue
            brain: Brain = a["brain"]
            cf = cost_factor(a["blueprint"])
            name = rng.choice(sorted(MACHINE_TASKS))
            ref, ex_ins, test_pool = get_machine_task(name)
            examples = [(copy.deepcopy(x), ref(copy.deepcopy(x))) for x in ex_ins]
            test_x = copy.deepcopy(rng.choice(test_pool))
            expected = ref(copy.deepcopy(test_x))
            if name not in brain.machine_programs and rng.random() < float(a["blueprint"]["social"]):
                e = self.culture["machine_procedures"].get(name)
                if e:
                    brain.learn_machine_from_demo(name, e["program"], examples)
            if name in brain.machine_programs:
                r = brain.execute_machine_program(name, test_x)
                self._charge(a, r["steps"])
                if r["status"] != "ok":
                    a["energy"] -= 4.0 * cf  # burn: fault on a real job
                    machine_faults += 1
                elif r["output"] == expected:
                    a["energy"] += 14.0; a["wins"] += 1; wins += 1; machine_wins += 1
            else:
                before = brain.activations
                if brain.learn_machine_program(name, examples):
                    self._charge(a, max(0, brain.activations - before) * 0.1)
                    r = brain.execute_machine_program(name, test_x)
                    self._charge(a, r["steps"])
                    if r["status"] != "ok":
                        a["energy"] -= 4.0 * cf
                        machine_faults += 1
                    elif r["output"] == expected:
                        a["energy"] += 14.0; a["wins"] += 1; wins += 1; machine_wins += 1
                else:
                    self._charge(a, max(0, brain.activations - before) * 0.1)

        # contributions to shared culture (after learning, before upkeep)
        for a in alive:
            self._contribute(a)

        # 5) upkeep + disuse pruning; fitness for this season
        for a in alive:
            cf = cost_factor(a["blueprint"])
            a["energy"] -= a["brain"].neurons * 0.01 * cf
            gain = a["energy"] - start.get(a["id"], a["energy"])
            if gain <= 0:
                a["brain"].prune_idle()
            a["last_fitness"] = round(gain + 4.0 * a["wins"], 3)
            a["energy"] = max(0.0, min(a["energy"], 230.0))

        # 6) selection + breeding of BLUEPRINTS (children are fresh brains)
        self._select_and_breed()
        self.generation += 1
        row = self._stats_row(wins, machine_faults, machine_wins)
        self.history.append(row)
        return row

    def _select_and_breed(self) -> None:
        rng = self.rng
        capacity = int(self.config["carrying_capacity"])
        survivors = [a for a in self.agents if a["energy"] > 0]
        if len(survivors) < 8:  # extinction guard: keep the best sparks alive
            ranked = sorted(self.agents, key=lambda a: -a["last_fitness"])
            survivors = ranked[:max(8, len(ranked) // 2)]
            for a in survivors:
                a["energy"] = max(a["energy"], 60.0)
        births_target = max(0, int(capacity * 0.28))
        adult_slots = max(8, capacity - births_target)
        ranked = sorted(survivors, key=lambda a: -a["last_fitness"])
        if len(ranked) > adult_slots:
            keep_n = int(adult_slots * 0.85)
            keep = ranked[:keep_n]
            rest = ranked[keep_n:]
            rng.shuffle(rest)
            survivors = keep + rest[:adult_slots - keep_n]

        def tournament(pool):
            cands = [rng.choice(pool) for _ in range(min(4, len(pool)))]
            return max(cands, key=lambda a: a["last_fitness"])

        energies = sorted(a["energy"] for a in survivors)
        threshold = min(70.0, max(30.0, energies[int(len(energies) * 0.6)])) if energies else 70.0
        children = []
        ranked_parents = sorted(survivors, key=lambda a: -a["last_fitness"])
        for parent in ranked_parents:
            if len(children) >= births_target:
                break
            if parent["energy"] < threshold or parent["energy"] - 12.0 < 8.0:
                continue
            if rng.random() > 0.5 + 0.5 * float(parent["blueprint"]["learn_rate"]):
                continue
            partner = tournament(survivors)
            child_bp = mutate(crossover(parent["blueprint"], partner["blueprint"], rng), rng)
            parent["energy"] -= 12.0
            child = self._new_agent(child_bp, parent_id=parent["id"],
                                    energy=45.0, lineage=parent["lineage"])
            # cultural inheritance: copies from the POOL (not from genes)
            self._learn_from_culture(child, max_words=2, max_procs=1)
            children.append(child)
        still = []
        for a in survivors:
            a["age"] += 1
            a["wins"] = 0
            a["brain"].season_activations = 0
            if a["age"] <= 10 + int(8 * float(a["blueprint"]["metabolism"])):
                still.append(a)
        self.agents = still + children

    def _stats_row(self, wins: int, machine_faults: int = 0, machine_wins: int = 0) -> Dict:
        ag = self.agents or []
        if not ag:
            return {"gen": self.generation, "pop": 0, "wins": wins}
        avg = lambda f: round(sum(f(a) for a in ag) / len(ag), 4)  # noqa: E731
        return {
            "gen": self.generation, "pop": len(ag), "wins": wins,
            "avg_neurons": avg(lambda a: a["brain"].neurons),
            "avg_max_neurons_bp": avg(lambda a: a["blueprint"]["max_neurons"]),
            "avg_learn_rate": avg(lambda a: a["blueprint"]["learn_rate"]),
            "avg_pattern_context": avg(lambda a: a["blueprint"]["pattern_context"]),
            "avg_generalizer": avg(lambda a: a["blueprint"]["numeric_generalizer"]),
            "culture_words": len(self.culture["lexicon"]),
            "culture_procedures": len(self.culture["procedures"]),
            "culture_machine_programs": len(self.culture.get("machine_procedures", {})),
            "machine_faults": int(machine_faults), "machine_wins": int(machine_wins),
            "avg_energy": round(sum(a["energy"] for a in ag) / len(ag), 2),
        }

    def run_generations(self, n: int) -> List[Dict]:
        return [self.run_season() for _ in range(n)]

    # ---------------------------------------------------------- serialise
    def to_state(self) -> Dict:
        return {
            "format": "v2-world/1", "config": self.config,
            "generation": self.generation, "next_id": self.next_id,
            "culture": copy.deepcopy(self.culture),
            "history": self.history[-600:],
            "agents": [{
                "id": a["id"], "lineage": a["lineage"],
                "parent_id": a.get("parent_id"), "energy": a["energy"],
                "age": a["age"], "last_fitness": a["last_fitness"],
                "blueprint": dict(a["blueprint"]),
                "brain": a["brain"].freeze(),
            } for a in self.agents],
        }

    @classmethod
    def from_state(cls, state: Dict, seed: Optional[int] = None,
                   agents: Optional[List[Dict]] = None) -> "WorldV2":
        w = cls.__new__(cls)
        w.config = {**DEFAULT_CONFIG, **(state.get("config") or {})}
        w.rng = random.Random(seed if seed is not None else w.config["seed"] + state.get("generation", 0))
        w.generation = int(state.get("generation", 0))
        w.next_id = int(state.get("next_id", 1))
        w.culture = copy.deepcopy(state.get("culture") or {"lexicon": {}, "procedures": {}})
        w.culture.setdefault("machine_procedures", {})
        w.history = copy.deepcopy(state.get("history") or [])
        raw = agents if agents is not None else state.get("agents", [])
        w.agents = []
        for r in raw:
            brain = Brain.thaw(r["brain"], seed=w.rng.randrange(1 << 30))
            w.agents.append({"id": r["id"], "lineage": r.get("lineage", r["id"]),
                             "parent_id": r.get("parent_id"),
                             "blueprint": with_defaults(r["blueprint"]), "brain": brain,
                             "energy": float(r.get("energy", 80.0)),
                             "age": int(r.get("age", 0)),
                             "last_fitness": float(r.get("last_fitness", 0.0)),
                             "wins": 0})
            w.next_id = max(w.next_id, int(r["id"]) + 1)
        return w

    def best_agent(self) -> Optional[Dict]:
        if not self.agents:
            return None
        return max(self.agents, key=lambda a: (len(a["brain"].procedures)
                                               + len(a["brain"].machine_programs),
                                               len(a["brain"].meaning_to_signal),
                                               a["brain"].neurons, a["energy"]))


def initial_state(config: Dict) -> Dict:
    return WorldV2(config, seed=int(config.get("seed", 42))).to_state()
