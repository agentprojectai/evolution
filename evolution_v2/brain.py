"""Layer 2 — a lifetime brain developed from a blueprint.

The blueprint (blueprint.py) supplies only architecture: context sizes,
capacities, learning rates. Everything in here is LEARNED during one life:

  * pattern memory  — exact transition counts + optional delta (difference)
                      generaliser for numeric patterns,
  * lexicon         — invented signals bound to meanings by experience,
  * procedures      — programs (sequences of tool operations) learned by
                      practice or copied from a teacher/culture, stored and
                      executed on new inputs.

Neuron count is not fixed: storing a new pattern context, word, or
procedure step ALLOCATES neurons (up to the blueprint's evolvable budget,
evicting oldest memories beyond it); idle seasons PRUNE. Every use costs
activations, which the sandbox bills as energy — the same currency a phone
would pay in time/battery. `freeze()` exports blueprint + learned memory
as one small JSON for the phone runtime (phone.py).
"""
from __future__ import annotations
import random
from typing import Dict, List, Optional, Tuple

from .machine import TRANSFORM_OPS, default_fuel, execute_machine

# Tool operations are environment physics (like Python builtins), NOT a
# blueprint or a learned program. A program = a learned sequence of these.
OPS = [
    # list -> list
    "filter_pos", "filter_even", "map_sq", "map_abs", "map_double",
    "map_add1", "reverse",
    # list -> int
    "sum", "len", "max", "min", "first", "last", "count_pos", "count_even",
    # int -> int
    "double", "inc", "sq", "neg", "abs_int",
    # str -> str/list/int, dict -> list/int, list[str] -> list[str]/str
    "split_words", "upper", "lower", "word_count", "count_vowels",
    "chars", "reverse_str", "map_len", "map_first", "join_space",
    "keys", "values", "values_sum", "keys_count",
]
BASE_NEURONS = 8


def execute_ops(ops: List[str], x) -> Tuple[object, int, bool]:
    """Run a learned procedure (left-to-right pipeline) on input x.

    Returns (value, steps_used, ok). Shared semantics with phone.py —
    keep the two in sync; tests compare them on every task."""
    v = x
    steps = 0
    for op in ops:
        steps += 1
        try:
            if isinstance(v, dict):
                if op == "keys": v = list(v.keys())
                elif op == "values": v = list(v.values())
                elif op == "values_sum": v = sum(v.values())
                elif op == "keys_count": v = len(v)
                else: return None, steps, False
            elif isinstance(v, str):
                if op == "split_words": v = v.split()
                elif op == "upper": v = v.upper()
                elif op == "lower": v = v.lower()
                elif op == "word_count": v = len(v.split())
                elif op == "count_vowels": v = sum(1 for c in v if c in "aeiouAEIOU")
                elif op == "chars": v = list(v)
                elif op == "reverse_str": v = v[::-1]
                else: return None, steps, False
            elif isinstance(v, list):
                if op == "filter_pos": v = [t for t in v if t > 0]
                elif op == "filter_even": v = [t for t in v if t % 2 == 0]
                elif op == "map_sq": v = [t * t for t in v]
                elif op == "map_abs": v = [abs(t) for t in v]
                elif op == "map_double": v = [2 * t for t in v]
                elif op == "map_add1": v = [t + 1 for t in v]
                elif op == "reverse": v = list(reversed(v))
                elif op == "map_len": v = [len(t) for t in v]
                elif op == "map_first": v = [(t[0] if isinstance(t, str) and t else "") for t in v]
                elif op == "join_space": v = " ".join(str(t) for t in v)
                elif op == "upper": v = [(t.upper() if isinstance(t, str) else t) for t in v]
                elif op == "lower": v = [(t.lower() if isinstance(t, str) else t) for t in v]
                elif op == "sum": v = sum(v)
                elif op == "len": v = len(v)
                elif op == "max": v = max(v) if v else 0
                elif op == "min": v = min(v) if v else 0
                elif op == "first": v = v[0] if v else 0
                elif op == "last": v = v[-1] if v else 0
                elif op == "count_pos": v = sum(1 for t in v if t > 0)
                elif op == "count_even": v = sum(1 for t in v if t % 2 == 0)
                else: return None, steps, False
            elif isinstance(v, int):
                if op == "double": v = 2 * v
                elif op == "inc": v = v + 1
                elif op == "sq": v = v * v
                elif op == "neg": v = -v
                elif op == "abs_int": v = abs(v)
                else: return None, steps, False
            else:
                return None, steps, False
        except Exception:
            return None, steps, False
    return v, steps, True


def _best_token(counter: Dict):
    """Most frequent token; ties broken deterministically by repr."""
    top = max(counter.values())
    winners = [t for t, c in counter.items() if c == top]
    return sorted(winners, key=lambda t: repr(t))[0]


def _is_int_val(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class Brain:
    def __init__(self, blueprint: Dict, seed: int = 0):
        self.blueprint = dict(blueprint)
        self.blueprint.setdefault("machine_registers", 4)
        self.blueprint.setdefault("machine_memory", 16)
        self.rng = random.Random(seed)
        self.pattern_exact: Dict[Tuple, Dict] = {}
        self.pattern_delta: Dict[Tuple, Dict] = {}
        self.meaning_to_signal: Dict[str, Tuple[int, ...]] = {}
        self.signal_to_meaning: Dict[Tuple[int, ...], str] = {}
        self.procedures: Dict[str, List[str]] = {}
        # Python/C++ knowledge taught ONLY at freeze time (see
        # language_curriculum.py). Always empty during sandbox evolution.
        self.learned_languages: Dict[str, Dict[str, str]] = {}
        self.machine_programs: Dict[str, List[List]] = {}
        self.machine_memory: List = []
        self.activations = 0          # lifetime compute spent (energy proxy)
        self.season_activations = 0
        self.expert_wins = {"delta": 0, "exact": 0, "guess": 0}

    # ------------------------------------------------------------- neurons
    @property
    def neurons(self) -> int:
        return (BASE_NEURONS + len(self.pattern_exact) + len(self.pattern_delta)
                + len(self.meaning_to_signal)
                + sum(len(p) for p in self.procedures.values())
                + sum(len(e) for e in self.learned_languages.values())
                + sum(len(pr) for pr in self.machine_programs.values()))

    def _can_grow(self) -> bool:
        p = 0.2 + 0.8 * float(self.blueprint.get("plasticity", 0.5))
        return self.rng.random() <= p

    def _ensure_room(self, extra: int = 1) -> bool:
        """Make room for `extra` new neurons within the blueprint budget,
        evicting oldest pattern memories first, then oldest words."""
        budget = int(self.blueprint["max_neurons"])
        while self.neurons + extra > budget:
            if self.pattern_exact:
                self.pattern_exact.pop(next(iter(self.pattern_exact)))
            elif self.pattern_delta:
                self.pattern_delta.pop(next(iter(self.pattern_delta)))
            elif self.meaning_to_signal:
                m = next(iter(self.meaning_to_signal))
                s = self.meaning_to_signal.pop(m)
                self.signal_to_meaning.pop(s, None)
            else:
                return False
        return True

    def prune_idle(self) -> int:
        """Disuse pruning (end of a winless/idle season): oldest pattern
        contexts fade; the neuron count really falls."""
        removed = 0
        if self.pattern_exact:
            n = max(1, int(len(self.pattern_exact) * 0.08))
            for _ in range(min(n, len(self.pattern_exact))):
                self.pattern_exact.pop(next(iter(self.pattern_exact)))
                removed += 1
        return removed

    # -------------------------------------------------------------- patterns
    def _store(self, table: Dict, ctx: Tuple, token) -> None:
        if ctx not in table:
            if not self._can_grow() or not self._ensure_room(1):
                return
            table[ctx] = {}
        table[ctx][token] = table[ctx].get(token, 0) + 1

    def observe_sequence(self, tokens: List) -> int:
        """Wire in one experienced sequence. The blueprint's context size,
        capacity, learn rate and generaliser decide WHAT can be stored;
        the sequence itself is lifetime information."""
        C = int(self.blueprint["pattern_context"])
        cap = int(self.blueprint["pattern_capacity"])
        lr = float(self.blueprint["learn_rate"])
        generaliser = float(self.blueprint.get("numeric_generalizer", 0)) > 0.5
        steps = 0
        deltas = [tokens[i] - tokens[i - 1] for i in range(1, len(tokens))
                  if isinstance(tokens[i], int) and isinstance(tokens[i - 1], int)]
        all_int = len(deltas) == max(0, len(tokens) - 1)
        for i in range(1, len(tokens)):
            steps += 1
            if self.rng.random() > lr:
                continue
            for L in range(1, C + 1):
                if i >= L:
                    self._store(self.pattern_exact, tuple(tokens[i - L:i]), tokens[i])
            if generaliser and all_int and i >= 2:
                # delta context: the L differences just before position i
                for L in range(1, C + 1):
                    if i - 1 >= L:
                        ctx = tuple(deltas[i - 1 - L:i - 1])
                        self._store(self.pattern_delta, ctx, deltas[i - 1])
            if len(self.pattern_exact) + len(self.pattern_delta) > cap:
                # capacity reached: fade oldest exact context
                if self.pattern_exact:
                    self.pattern_exact.pop(next(iter(self.pattern_exact)))
        self.activations += steps
        self.season_activations += steps
        return steps

    def predict_next(self, prefix: List) -> Tuple[object, str, int]:
        """Predict the next token from LEARNED memory only. A newborn
        (empty memory) can only guess — the blueprint alone knows nothing."""
        self.activations += 1
        self.season_activations += 1
        if not prefix:
            return 0, "guess", 1
        C = int(self.blueprint["pattern_context"])
        generaliser = float(self.blueprint.get("numeric_generalizer", 0)) > 0.5
        if generaliser and len(prefix) >= 2 and all(isinstance(t, int) for t in prefix):
            deltas = [prefix[i] - prefix[i - 1] for i in range(1, len(prefix))]
            for L in range(min(C, len(deltas)), 0, -1):
                ctx = tuple(deltas[-L:])
                if ctx in self.pattern_delta:
                    return prefix[-1] + _best_token(self.pattern_delta[ctx]), "delta", 1
        for L in range(min(C, len(prefix)), 0, -1):
            ctx = tuple(prefix[-L:])
            if ctx in self.pattern_exact:
                return _best_token(self.pattern_exact[ctx]), "exact", 1
        return prefix[-1], "guess", 1

    def note_result(self, expert: str, correct: bool) -> None:
        if correct and expert in self.expert_wins:
            self.expert_wins[expert] += 1

    # -------------------------------------------------------------- language
    def invent_signal(self) -> Tuple[int, ...]:
        """Invent an arbitrary signal: blueprint supplies the alphabet and
        slot count; the particular signal means nothing until associated."""
        prims = int(self.blueprint["symbol_primitives"])
        length = int(self.blueprint["signal_length"])
        for _ in range(32):
            sig = tuple(self.rng.randrange(prims) for _ in range(length))
            if sig not in self.signal_to_meaning:
                return sig
        return tuple(self.rng.randrange(prims) for _ in range(length))

    def associate_signal(self, signal: Tuple[int, ...], meaning: str) -> bool:
        """Bind a heard/seen signal to a meaning (lifetime learning).
        Growth-gated and capacity-bounded by the blueprint."""
        signal = tuple(int(s) for s in signal)
        if self.meaning_to_signal.get(meaning) == signal:
            return False
        if meaning not in self.meaning_to_signal:
            if not self._can_grow() or not self._ensure_room(1):
                return False
            cap = int(self.blueprint["vocab_capacity"])
            while len(self.meaning_to_signal) >= cap and self.meaning_to_signal:
                m = next(iter(self.meaning_to_signal))
                s = self.meaning_to_signal.pop(m)
                self.signal_to_meaning.pop(s, None)
        old = self.meaning_to_signal.get(meaning)
        if old is not None:
            self.signal_to_meaning.pop(old, None)
        self.meaning_to_signal[meaning] = signal
        self.signal_to_meaning[signal] = meaning
        return True

    def encode(self, meaning: str) -> Optional[Tuple[int, ...]]:
        """Speak a meaning if it has been learned; otherwise stay silent
        (the sandbox may let the agent invent one on the spot)."""
        self.activations += 1
        self.season_activations += 1
        return self.meaning_to_signal.get(meaning)

    def decode(self, signal: Tuple[int, ...]) -> Optional[str]:
        self.activations += 1
        self.season_activations += 1
        return self.signal_to_meaning.get(tuple(int(s) for s in signal))

    def learn_from_event(self, meaning: str, signal: Optional[Tuple[int, ...]] = None):
        """Experience binds signal↔meaning. With no signal supplied the
        agent invents one (first naming) and remembers it."""
        self.activations += 1
        self.season_activations += 1
        if signal is None:
            signal = self.meaning_to_signal.get(meaning) or self.invent_signal()
        self.associate_signal(signal, meaning)
        return signal

    # ------------------------------------------------------------ procedures
    def _score_ops(self, ops: List[str], examples) -> float:
        total = 0.0
        for x, expected in examples:
            got, _s, ok = execute_ops(ops, x)
            if not ok:
                continue
            if got == expected:
                total += 1.0
            elif isinstance(got, int) and isinstance(expected, int):
                total += 0.5 * max(0.0, 1.0 - abs(got - expected) / (abs(expected) + 2.0))
            elif isinstance(got, list) and isinstance(expected, list) and expected:
                hit = sum(1 for a, b in zip(got, expected) if a == b)
                total += 0.5 * hit / max(len(got), len(expected), 1)
            elif isinstance(got, str) and isinstance(expected, str) and expected:
                hit = sum(1 for a, b in zip(got, expected) if a == b)
                total += 0.5 * hit / max(len(got), len(expected), 1)
        return total / max(1, len(examples))

    def _store_procedure(self, name: str, ops: List[str]) -> bool:
        ops = list(ops)
        if not ops or len(ops) > int(self.blueprint["procedure_steps"]):
            return False
        if self.procedures.get(name) == ops:
            return False
        if name not in self.procedures:
            if not self._can_grow() or not self._ensure_room(len(ops)):
                return False
            cap = int(self.blueprint["procedure_capacity"])
            while len(self.procedures) >= cap and self.procedures:
                self.procedures.pop(next(iter(self.procedures)))
        self.procedures[name] = ops
        return True

    def learn_procedure_from_demo(self, name: str, ops: List[str], examples=None) -> bool:
        """Copy a teacher's/culture's procedure. Verified against examples
        when given — copied code must actually work before it is kept."""
        if examples is not None and self._score_ops(list(ops), examples) < 1.0:
            return False
        return self._store_procedure(name, list(ops))

    def learn_procedure(self, name: str, examples, seed_ops=None) -> bool:
        """Learn a procedure by lifetime practice: trial candidates are
        scored on the given examples and mutated (the explore gene sizes
        the practice budget). Only a perfect-on-examples program is kept.
        The resulting program is a MEMORY — nothing about it was in the
        blueprint beyond length/capacity limits."""
        if name in self.procedures and self._score_ops(self.procedures[name], examples) >= 1.0:
            return True
        max_steps = int(self.blueprint["procedure_steps"])
        explore = float(self.blueprint.get("explore", 0.3))
        pop_n = min(64, int(10 + 54 * explore))
        gens = int(8 + 10 * explore)
        rng = self.rng

        # --- typed practice: only operations applicable to the current
        # value type are tried (tool-use wiring in the brain plan), and all
        # typed two-step combinations are enumerated before random search.
        TRANS = {
            "list_int": {"filter_pos": "list_int", "filter_even": "list_int",
                         "map_sq": "list_int", "map_abs": "list_int",
                         "map_double": "list_int", "map_add1": "list_int",
                         "reverse": "list_int", "sum": "int", "len": "int",
                         "max": "int", "min": "int", "first": "int",
                         "last": "int", "count_pos": "int", "count_even": "int"},
            "list_str": {"upper": "list_str", "lower": "list_str",
                         "map_first": "list_str", "reverse": "list_str",
                         "map_len": "list_int", "join_space": "str",
                         "len": "int", "first": "str", "chars": "list_str"},
            "str": {"split_words": "list_str", "upper": "str", "lower": "str",
                    "reverse_str": "str", "word_count": "int",
                    "count_vowels": "int", "chars": "list_str"},
            "dict": {"keys": "list_str", "values": "list_int",
                     "values_sum": "int", "keys_count": "int"},
            "int": {"double": "int", "inc": "int", "sq": "int",
                    "neg": "int", "abs_int": "int"},
        }

        def start_type():
            for x, _e in examples:
                if isinstance(x, dict):
                    return "dict"
                if isinstance(x, str):
                    return "str"
                if isinstance(x, int):
                    return "int"
                if isinstance(x, list) and x:
                    return "list_str" if isinstance(x[0], str) else "list_int"
            return "list_int"

        s0 = start_type()

        def rand_prog():
            prog, state = [], s0
            for _ in range(rng.randint(1, max_steps)):
                opts = TRANS.get(state, {})
                if not opts:
                    break
                op = rng.choice(list(opts))
                prog.append(op)
                state = opts[op]
            return prog or [rng.choice(OPS)]

        typed_pairs = [[o1, o2] for o1, st in TRANS[s0].items()
                       for o2 in TRANS.get(st, {})]
        pop = [[op] for op in OPS] + typed_pairs  # singles, then all typed pairs
        if seed_ops:  # bug-fix start: the broken program + one-change neighbours
            seed = list(seed_ops)[:max_steps]
            variants = [seed]
            for _ in range(14):
                var = list(seed); r = rng.random()
                if r < 0.4 and var:
                    var[rng.randrange(len(var))] = rng.choice(OPS)
                elif r < 0.7 and len(var) < max_steps:
                    var.insert(rng.randrange(len(var) + 1), rng.choice(OPS))
                elif len(var) > 1:
                    var.pop(rng.randrange(len(var)))
                variants.append(var)
            pop = variants + pop
        while len(pop) < pop_n:
            pop.append(rand_prog())
        pop = pop[:max(pop_n, 220)]
        best, best_score = None, -1.0
        for _g in range(gens):
            scored = []
            for prog in pop:
                s = self._score_ops(prog, examples)
                self.activations += len(examples)
                self.season_activations += len(examples)
                scored.append((s, prog))
                if s > best_score:
                    best_score, best = s, prog
            if best_score >= 1.0:
                break
            scored.sort(key=lambda t: -t[0])
            elites = [p for _s, p in scored[:max(2, pop_n // 6)]]
            pop = list(elites)
            while len(pop) < pop_n:
                parent = list(rng.choice(scored[:max(3, pop_n // 2)])[1])
                r = rng.random()
                if r < 0.45 and parent:  # mutate one op
                    parent[rng.randrange(len(parent))] = rng.choice(OPS)
                elif r < 0.75 and len(parent) < max_steps:  # insert
                    parent.insert(rng.randrange(len(parent) + 1), rng.choice(OPS))
                elif r < 0.9 and len(parent) > 1:  # delete
                    parent.pop(rng.randrange(len(parent)))
                else:  # swap two
                    if len(parent) >= 2:
                        i, j = rng.sample(range(len(parent)), 2)
                        parent[i], parent[j] = parent[j], parent[i]
                    else:
                        parent = rand_prog()
                pop.append(parent)
        if best_score < 1.0 and max_steps >= 3:
            # Phase B: systematic typed triples ending in the expected type.
            # Compositional practice: try (op1, op2, finishing-op) in order,
            # billed per evaluation like all practice. Early-exits on a hit.
            def expected_type():
                for _x, e in examples:
                    if isinstance(e, dict):
                        return "dict"
                    if isinstance(e, str):
                        return "str"
                    if isinstance(e, list) and e:
                        return "list_str" if isinstance(e[0], str) else "list_int"
                    if isinstance(e, int):
                        return "int"
                return "int"
            want = expected_type()
            for o1, st1 in TRANS[s0].items():
                for o2, st2 in TRANS.get(st1, {}).items():
                    for o3, st3 in TRANS.get(st2, {}).items():
                        if st3 != want:
                            continue
                        prog = [o1, o2, o3]
                        sc = self._score_ops(prog, examples)
                        self.activations += len(examples)
                        self.season_activations += len(examples)
                        if sc > best_score:
                            best_score, best = sc, prog
                        if sc >= 1.0:
                            return self._store_procedure(name, prog)
        if best is not None and best_score >= 1.0:
            return self._store_procedure(name, best)
        return False

    def repair_procedure(self, name: str, broken_ops, examples) -> bool:
        """Bug-fix: start from a broken procedure (one-change neighbours are
        practised first), keep only a program perfect on the examples. This
        is the read-error → try → fix loop, in miniature."""
        if name in self.procedures and self._score_ops(self.procedures[name], examples) >= 1.0:
            return True
        return self.learn_procedure(name, examples, seed_ops=list(broken_ops))

    def execute_procedure(self, name: str, x):
        ops = self.procedures.get(name)
        if not ops:
            return None, 0, False
        v, steps, ok = execute_ops(ops, x)
        self.activations += steps
        self.season_activations += steps
        return v, steps, ok

    # --------------------------------------------------- inner computer
    def _machine_dims(self):
        return (int(self.blueprint.get("machine_registers", 4)),
                int(self.blueprint.get("machine_memory", 16)))

    def run_machine(self, program, x, fuel=None) -> Dict:
        """Run a program on this agent's inner computer. Returns the real
        feedback dict (output, or a fault burn). Steps are billed as
        activations; the final memory snapshot is kept as its workspace."""
        regs, mem = self._machine_dims()
        if fuel is None:
            fuel = default_fuel(self.blueprint)
        result = execute_machine(program, x, registers=regs,
                                 memory_cells=mem, fuel=fuel)
        self.activations += result["steps"]
        self.season_activations += result["steps"]
        self.machine_memory = list(result["memory"])
        return result

    def _score_machine(self, program, examples) -> float:
        total = 0.0
        for x, expected in examples:
            r = self.run_machine(program, x)
            if r["status"] != "ok":
                total -= 0.5  # burned: the machine itself rejected this
                continue
            got = r["output"]
            if got == expected:
                total += 1.0
            elif _is_int_val(got) and _is_int_val(expected):
                total += 0.5 * max(0.0, 1.0 - abs(got - expected) / (abs(expected) + 2.0))
            elif isinstance(got, list) and isinstance(expected, list) and expected:
                hit = sum(1 for a, b in zip(got, expected) if a == b)
                total += 0.5 * hit / max(len(got), len(expected), 1)
            elif isinstance(got, str) and isinstance(expected, str) and expected:
                hit = sum(1 for a, b in zip(got, expected) if a == b)
                total += 0.5 * hit / max(len(got), len(expected), 1)
        return total / max(1, len(examples))

    def _max_machine_instr(self) -> int:
        return min(20, 4 + int(self.blueprint.get("procedure_steps", 4)) * 2)

    def _store_machine_program(self, name: str, program) -> bool:
        prog = [list(i) for i in program]
        if not prog or len(prog) > max(20, self._max_machine_instr()):
            return False
        if self.machine_programs.get(name) == prog:
            return False
        if name not in self.machine_programs:
            if not self._can_grow() or not self._ensure_room(len(prog)):
                return False
            cap = int(self.blueprint["procedure_capacity"])
            while len(self.machine_programs) >= cap and self.machine_programs:
                self.machine_programs.pop(next(iter(self.machine_programs)))
        self.machine_programs[name] = prog
        return True

    def learn_machine_from_demo(self, name: str, program, examples=None) -> bool:
        """Copy a peer's/culture's machine program — kept only if the
        machine runs it fault-free and correct on the examples."""
        if examples is not None and self._score_machine(program, examples) < 1.0:
            return False
        return self._store_machine_program(name, program)

    def _rand_machine_instr(self, rng, max_instr: int):
        nreg, _mem = self._machine_dims()
        regs = [f"R{i}" for i in range(max(1, nreg))]
        dst = rng.choice(regs)
        src = rng.choice(regs + ["IN"])
        roll = rng.random()
        if roll < 0.10:
            return ["const", dst, rng.choice([0, 1, 2, -1, 10])]
        if roll < 0.18:
            return ["copy", dst, src]
        if roll < 0.24:
            return ["load_in", dst]
        if roll < 0.30:
            return [rng.choice(["add", "sub", "mul", "div", "mod"]), dst, src]
        if roll < 0.36:
            return [rng.choice(["inc", "dec"]), dst]
        if roll < 0.40:
            return ["len", dst, src]
        if roll < 0.78:
            return [rng.choice(TRANSFORM_OPS), dst, src]
        if roll < 0.84:
            return ["get", dst, src, rng.choice(regs)]
        if roll < 0.88:
            return ["append", dst, src]
        if roll < 0.93:
            return [rng.choice(["jump_if_pos", "jump_if_neg", "jump_if_zero"]),
                    src, rng.randrange(0, max_instr + 1)]
        if roll < 0.96:
            return ["jump", rng.randrange(0, max_instr + 1)]
        if roll < 0.98:
            return ["select_pos", dst, src, rng.choice(regs), rng.choice(regs)]
        return ["emit", src]

    def _rand_machine_program(self, rng, max_instr: int):
        nreg, _mem = self._machine_dims()
        regs = [f"R{i}" for i in range(max(1, nreg))]
        length = rng.randint(2, max_instr)
        prog = [self._rand_machine_instr(rng, max_instr) for _ in range(length)]
        if rng.random() < 0.85:
            prog[0] = ["load_in", regs[0]]
        prog[-1] = ["store_out", rng.choice(regs)]
        return prog

    def _mutate_machine_program(self, prog, rng, max_instr: int):
        out = [list(i) for i in prog]
        r = rng.random()
        if r < 0.4 and out:
            out[rng.randrange(len(out))] = self._rand_machine_instr(rng, max_instr)
        elif r < 0.65 and len(out) < max_instr:
            out.insert(rng.randrange(len(out) + 1),
                       self._rand_machine_instr(rng, max_instr))
        elif r < 0.85 and len(out) > 1:
            out.pop(rng.randrange(len(out)))
        elif len(out) >= 2:
            i, j = rng.sample(range(len(out)), 2)
            out[i], out[j] = out[j], out[i]
        return out

    def learn_machine_program(self, name: str, examples, seed_program=None) -> bool:
        """Learn to program its inner computer by trial: candidate programs
        are RUN FOR REAL on the examples; faults score below zero (burns),
        correct outputs score up. Only a fault-free, all-correct program
        is kept as memory. Budgets come from the blueprint."""
        if name in self.machine_programs and \
                self._score_machine(self.machine_programs[name], examples) >= 1.0:
            return True
        max_instr = self._max_machine_instr()
        nreg, _mem = self._machine_dims()
        explore = float(self.blueprint.get("explore", 0.3))
        pop_n = min(64, int(10 + 54 * explore))
        gens = int(8 + 10 * explore)
        rng = self.rng
        R = [f"R{i}" for i in range(max(1, nreg))]
        r0 = R[0]; r1 = R[1] if len(R) > 1 else R[0]; r2 = R[2] if len(R) > 2 else R[0]
        pop = []
        if seed_program:  # bug-fix start: broken program + neighbours
            seed = [list(i) for i in seed_program][:max_instr]
            pop.append(seed)
            for _ in range(14):
                pop.append(self._mutate_machine_program(seed, rng, max_instr))
        for op in TRANSFORM_OPS:  # single-transform templates
            pop.append([["load_in", r0], [op, r1, r0], ["store_out", r1]])
        first_ops = ["filter_pos", "filter_even", "map_sq", "map_abs",
                     "map_double", "map_add1", "reverse", "split_words",
                     "upper_of", "lower_of", "values_of", "keys_of"]
        second_ops = ["sum_all", "len_of", "max_of", "min_of", "count_pos",
                      "count_even", "first_of", "last_of", "upper_of",
                      "lower_of", "join_words", "word_count", "count_vowels",
                      "map_len", "map_first", "values_sum"]
        for o1 in first_ops:  # two-transform templates
            for o2 in second_ops:
                pop.append([["load_in", r0], [o1, r1, r0], [o2, r2, r1],
                            ["store_out", r2]])
        for arith in ("mul", "add", "sub"):  # arithmetic templates
            pop.append([["load_in", r0], [arith, r0, ["const", 2]], ["store_out", r0]])
        while len(pop) < pop_n:
            pop.append(self._rand_machine_program(rng, max_instr))
        pop = pop[:max(pop_n, 220)]
        best, best_score = None, -1e9
        for _g in range(gens):
            scored = []
            for prog in pop:
                sc = self._score_machine(prog, examples)
                scored.append((sc, prog))
                if sc > best_score:
                    best_score, best = sc, prog
            if best_score >= 1.0:
                break
            scored.sort(key=lambda t: -t[0])
            elites = [p for _s, p in scored[:max(2, pop_n // 6)]]
            pop = list(elites)
            while len(pop) < pop_n:
                parent = list(rng.choice(scored[:max(3, pop_n // 2)])[1])
                pop.append(self._mutate_machine_program(parent, rng, max_instr))
        if best is not None and best_score >= 1.0:
            return self._store_machine_program(name, best)
        return False

    def repair_machine_program(self, name: str, broken_program, examples) -> bool:
        """Fix a broken machine program: start from it, let real fault
        feedback guide the repair, keep only fault-free correct results."""
        if name in self.machine_programs and \
                self._score_machine(self.machine_programs[name], examples) >= 1.0:
            return True
        return self.learn_machine_program(name, examples, seed_program=broken_program)

    def execute_machine_program(self, name: str, x, fuel=None) -> Dict:
        prog = self.machine_programs.get(name)
        if not prog:
            return {"output": None, "status": "fault", "fault": "NO_PROGRAM",
                    "pc": 0, "steps": 0, "trace": [], "registers": {}, "memory": []}
        return self.run_machine(prog, x, fuel=fuel)

    # ------------------------------------------------------------ freeze
    def freeze(self) -> Dict:
        """Export blueprint + learned memories as one phone-ready JSON."""
        return {
            "format": "v2-frozen/1",
            "blueprint": dict(self.blueprint),
            "pattern_exact": [[list(ctx), [[t, c] for t, c in ctr.items()]]
                               for ctx, ctr in self.pattern_exact.items()],
            "pattern_delta": [[list(ctx), [[t, c] for t, c in ctr.items()]]
                               for ctx, ctr in self.pattern_delta.items()],
            "lexicon": [[m, list(s)] for m, s in self.meaning_to_signal.items()],
            "procedures": {k: list(v) for k, v in self.procedures.items()},
            "learned_languages": {k: dict(v) for k, v in self.learned_languages.items()},
            "machine_programs": {k: [list(i) for i in v] for k, v in self.machine_programs.items()},
            "machine_memory": list(self.machine_memory),
            "stats": {"neurons": self.neurons,
                      "activations": self.activations},
        }

    @classmethod
    def thaw(cls, frozen: Dict, seed: int = 0) -> "Brain":
        b = cls(frozen["blueprint"], seed=seed)
        for ctx, ctr in frozen.get("pattern_exact", []):
            b.pattern_exact[tuple(ctx)] = {t: int(c) for t, c in ctr}
        for ctx, ctr in frozen.get("pattern_delta", []):
            b.pattern_delta[tuple(ctx)] = {t: int(c) for t, c in ctr}
        for meaning, signal in frozen.get("lexicon", []):
            sig = tuple(int(s) for s in signal)
            b.meaning_to_signal[meaning] = sig
            b.signal_to_meaning[sig] = meaning
        b.procedures = {k: list(v) for k, v in frozen.get("procedures", {}).items()}
        b.learned_languages = {k: dict(v) for k, v in (frozen.get("learned_languages") or {}).items()}
        b.machine_programs = {k: [list(i) for i in v] for k, v in (frozen.get("machine_programs") or {}).items()}
        b.machine_memory = list(frozen.get("machine_memory") or [])
        return b
