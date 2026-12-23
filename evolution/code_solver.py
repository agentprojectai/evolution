"""Evolved program synthesis — the 'agentic coder' stage.

An organism does NOT start with a language model.  Its `code`, `abstraction`
and `language` genes determine:

  * which programming primitives are unlocked at all (level 0: only
    sum/len/constants; higher levels add arithmetic, conditionals,
    filtering/mapping over lists, ...),
  * how large a population of candidate programs it can grow inside its
    lifetime, and for how many inner generations (its search budget),
  * how much energy it must spend per candidate evaluated (thinking tokens).

Inside one lifetime a tiny genetic-programming loop mutates program trees,
tests them on visible examples, and keeps the best.  The engine then grades
the winner on hidden tests.  Only organisms whose ancestors evolved the
prerequisite genes can even enter this market — and wasteful search bankrupts
them.  When a program passes, it is saved as a champion: literal code written
by evolution, e.g. ``def solve(xs): return sum([x for x in xs if x > 0])``.
"""
from __future__ import annotations
import random
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------
# Task bank: integer functions of a list.  Reference implementations are used
# ONLY by the engine to grade hidden tests; organisms see `examples`.
# --------------------------------------------------------------------------
def _ref(name, xs):
    if name == "sum_list":        return sum(xs)
    if name == "count_positive":  return sum(1 for x in xs if x > 0)
    if name == "count_even":      return sum(1 for x in xs if x % 2 == 0)
    if name == "sum_squares":     return sum(x * x for x in xs)
    if name == "positive_sum":    return sum(x for x in xs if x > 0)
    if name == "max_plus_len":    return (max(xs) if xs else 0) + len(xs)
    if name == "span":            return (max(xs) - min(xs)) if xs else 0
    if name == "ends_sum":        return (xs[0] + xs[-1]) if len(xs) >= 2 else (xs[0] if xs else 0)
    if name == "double_positive": return 2 * sum(x for x in xs if x > 0)
    if name == "sum_abs":         return sum(abs(x) for x in xs)
    raise KeyError(name)

CASES = [[], [5], [1, 2, 3, 4], [-3, -1, 0, 2, 7], [4, 4, 4], [10, -2, 3, -8, 0, 6], [7, -7, 7, -7]]
TASK_NAMES = ["sum_list", "count_positive", "count_even", "sum_squares",
              "positive_sum", "max_plus_len", "span", "ends_sum",
              "double_positive", "sum_abs"]

# Minimum unlock level per task, so the curriculum is a real staircase.
TASK_LEVEL = {"sum_list": 0, "count_positive": 2, "ends_sum": 1, "max_plus_len": 1,
              "span": 1, "count_even": 2, "positive_sum": 3, "sum_abs": 3,
              "sum_squares": 4, "double_positive": 4}


def task_spec(name: str) -> Dict:
    tests = [(list(xs), _ref(name, list(xs))) for xs in CASES]
    return {"name": name, "tests": tests, "examples": tests[:3],
            "hidden": tests[3:], "min_level": TASK_LEVEL[name]}


def unlock_level(genome: Dict) -> int:
    """0..4 — how much of the programming language this organism's brain
    has evolved access to.  All three genes must grow together."""
    score = (genome.get("code", 0) * 0.5 + genome.get("abstraction", 0) * 0.3
             + genome.get("language", 0) * 0.2)
    if score < 0.08: return 0
    if score < 0.22: return 1
    if score < 0.38: return 2
    if score < 0.55: return 3
    return 4


# --------------------------------------------------------------------------
# Program trees.  Node = tuple (kind, children...).  Types: 'int' | 'list'.
# --------------------------------------------------------------------------
INT_LEAVES_L0 = ["sum_xs", "len_xs", "const0", "const1"]
INT_LEAVES_L1 = INT_LEAVES_L0 + ["const2", "const10", "first_xs", "last_xs", "max_xs", "min_xs"]
LIST_OPS_L3 = ["filter_pos", "filter_even", "reverse_xs", "map_add1"]
LIST_OPS_L4 = ["map_sq", "map_abs", "map_neg"]
LIST_LEAF = ["xs"]


def _eval(node, xs):
    kind = node[0]
    if kind == "xs":       return list(xs)
    if kind == "const0":   return 0
    if kind == "const1":   return 1
    if kind == "const2":   return 2
    if kind == "const10":  return 10
    if kind == "sum_xs":   return sum(xs)
    if kind == "len_xs":   return len(xs)
    if kind == "first_xs": return xs[0] if xs else 0
    if kind == "last_xs":  return xs[-1] if xs else 0
    if kind == "max_xs":   return max(xs) if xs else 0
    if kind == "min_xs":   return min(xs) if xs else 0
    if kind == "sum_list": return sum(_eval(node[1], xs))
    if kind == "len_list": return len(_eval(node[1], xs))
    if kind == "count_pos": return sum(1 for x in _eval(node[1], xs) if x > 0)
    if kind == "count_even": return sum(1 for x in _eval(node[1], xs) if x % 2 == 0)
    if kind == "max_list": return max(_eval(node[1], xs), default=0)
    if kind == "min_list": return min(_eval(node[1], xs), default=0)
    if kind == "filter_pos":  return [x for x in _eval(node[1], xs) if x > 0]
    if kind == "filter_even": return [x for x in _eval(node[1], xs) if x % 2 == 0]
    if kind == "reverse_xs":  return list(reversed(_eval(node[1], xs)))
    if kind == "map_add1": return [x + 1 for x in _eval(node[1], xs)]
    if kind == "map_sq":   return [x * x for x in _eval(node[1], xs)]
    if kind == "map_abs":  return [abs(x) for x in _eval(node[1], xs)]
    if kind == "map_neg":  return [-x for x in _eval(node[1], xs)]
    if kind == "add": return _eval(node[1], xs) + _eval(node[2], xs)
    if kind == "sub": return _eval(node[1], xs) - _eval(node[2], xs)
    if kind == "mul": return _eval(node[1], xs) * _eval(node[2], xs)
    if kind == "floordiv":
        d = _eval(node[2], xs)
        return _eval(node[1], xs) // d if d != 0 else 0
    if kind == "mod":
        d = _eval(node[2], xs)
        return _eval(node[1], xs) % d if d != 0 else 0
    if kind == "neg": return -_eval(node[1], xs)
    if kind == "abs": return abs(_eval(node[1], xs))
    if kind == "if_pos": return _eval(node[2], xs) if _eval(node[1], xs) > 0 else _eval(node[3], xs)
    if kind == "list_to_int_first": 
        v = _eval(node[1], xs)
        return v[0] if isinstance(v, list) and v else 0
    raise ValueError(kind)


def _render(node) -> str:
    kind = node[0]
    simple = {
        "xs": "xs", "const0": "0", "const1": "1", "const2": "2", "const10": "10",
        "sum_xs": "sum(xs)", "len_xs": "len(xs)",
        "first_xs": "(xs[0] if xs else 0)", "last_xs": "(xs[-1] if xs else 0)",
        "max_xs": "max(xs, default=0)", "min_xs": "min(xs, default=0)",
    }
    if kind in simple: return simple[kind]
    if kind == "sum_list": return f"sum({_render(node[1])})"
    if kind == "len_list": return f"len({_render(node[1])})"
    if kind == "count_pos": return f"sum(1 for x in {_render(node[1])} if x > 0)"
    if kind == "count_even": return f"sum(1 for x in {_render(node[1])} if x % 2 == 0)"
    if kind == "max_list": return f"max({_render(node[1])}, default=0)"
    if kind == "min_list": return f"min({_render(node[1])}, default=0)"
    if kind == "filter_pos": return f"[x for x in {_render(node[1])} if x > 0]"
    if kind == "filter_even": return f"[x for x in {_render(node[1])} if x % 2 == 0]"
    if kind == "reverse_xs": return f"list(reversed({_render(node[1])}))"
    if kind == "map_add1": return f"[x + 1 for x in {_render(node[1])}]"
    if kind == "map_sq": return f"[x * x for x in {_render(node[1])}]"
    if kind == "map_abs": return f"[abs(x) for x in {_render(node[1])}]"
    if kind == "map_neg": return f"[-x for x in {_render(node[1])}]"
    if kind == "add": return f"({_render(node[1])} + {_render(node[2])})"
    if kind == "sub": return f"({_render(node[1])} - {_render(node[2])})"
    if kind == "mul": return f"({_render(node[1])} * {_render(node[2])})"
    if kind == "floordiv": return f"({_render(node[1])} // {_render(node[2])} if {_render(node[2])} != 0 else 0)"
    if kind == "mod": return f"({_render(node[1])} % {_render(node[2])} if {_render(node[2])} != 0 else 0)"
    if kind == "neg": return f"(-{_render(node[1])})"
    if kind == "abs": return f"abs({_render(node[1])})"
    if kind == "if_pos": return f"({_render(node[2])} if {_render(node[1])} > 0 else {_render(node[3])})"
    if kind == "list_to_int_first": return f"({_render(node[1])}[0] if {_render(node[1])} else 0)"
    raise ValueError(kind)


def render_program(node) -> str:
    return f"def solve(xs):\n    return {_render(node)}\n"


def _node_type(node) -> str:
    if node[0] in ("xs", "filter_pos", "filter_even", "reverse_xs",
                   "map_add1", "map_sq", "map_abs", "map_neg"):
        return "list"
    return "int"


def _random_tree(rng: random.Random, level: int, want: str = "int", depth: int = 3):
    if depth <= 0 or rng.random() < 0.35:
        if want == "list":
            return (rng.choice(LIST_LEAF),)
        leaves = INT_LEAVES_L1 if level >= 1 else INT_LEAVES_L0
        return (rng.choice(leaves),)
    if want == "list":
        ops = []
        if level >= 3: ops += LIST_OPS_L3
        if level >= 4: ops += LIST_OPS_L4
        if not ops:
            return ("xs",)
        return (rng.choice(ops), _random_tree(rng, level, "list", depth - 1))
    # int node
    choices = ["agg"]
    if level >= 1: choices += ["binop"]
    if level >= 2: choices += ["binop", "unary", "count"]
    if level >= 3: choices += ["agg", "cond"]
    pick = rng.choice(choices)
    if pick == "agg":
        agg = rng.choice(["sum_list", "len_list"] + (["max_list", "min_list"] if level >= 1 else []))
        return (agg, _random_tree(rng, level, "list", depth - 1))
    if pick == "count":
        return (rng.choice(["count_pos", "count_even"]),
                _random_tree(rng, level, "list", depth - 1))
    if pick == "unary":
        return (rng.choice(["neg", "abs"]), _random_tree(rng, level, "int", depth - 1))
    if pick == "cond":
        return ("if_pos", _random_tree(rng, level, "int", depth - 1),
                _random_tree(rng, level, "int", depth - 1),
                _random_tree(rng, level, "int", depth - 1))
    op = rng.choice(["add", "sub", "mul"] if level >= 2 else ["add", "sub"])
    if level >= 2 and rng.random() < 0.2:
        op = rng.choice(["add", "sub", "mul", "floordiv", "mod"])
    return (op, _random_tree(rng, level, "int", depth - 1),
            _random_tree(rng, level, "int", depth - 1))


def _mutate(node, rng: random.Random, level: int, depth: int = 4):
    if rng.random() < 0.18 or depth <= 0 or len(node) == 1:
        want = _node_type(node)
        return _random_tree(rng, level, want, depth=2)
    kind = node[0]
    if len(node) == 2:
        return (kind, _mutate(node[1], rng, level, depth - 1))
    if len(node) == 3:
        return (kind, _mutate(node[1], rng, level, depth - 1),
                _mutate(node[2], rng, level, depth - 1))
    return (kind, _mutate(node[1], rng, level, depth - 1),
            _mutate(node[2], rng, level, depth - 1),
            _mutate(node[3], rng, level, depth - 1))


def _evaluate(node, spec: Dict) -> Tuple[float, int]:
    """Fitness on visible examples: exact matches + closeness. Returns
    (score 0..1+, evaluations_used)."""
    score = 0.0
    for xs, expected in spec["examples"]:
        try:
            got = _eval(node, list(xs))
        except Exception:
            got = None
        if got == expected:
            score += 1.0
        elif isinstance(got, int):
            denom = max(1.0, abs(expected))
            score += max(0.0, 0.4 - abs(got - expected) / denom * 0.4)
    return score / max(1, len(spec["examples"])), len(spec["examples"])


def grade_hidden(node, spec: Dict) -> Tuple[bool, float]:
    ok = 0
    for xs, expected in spec["hidden"]:
        try:
            if _eval(node, list(xs)) == expected:
                ok += 1
        except Exception:
            pass
    frac = ok / max(1, len(spec["hidden"]))
    return frac == 1.0, frac


def fresh_inputs(rng: random.Random, count: int = 12) -> List[List[int]]:
    """Brand-new test inputs, generated at grading time (guardrail).

    Includes semantic edge cases (empty, singleton, all-equal, all-negative,
    zeros) plus random lists. The caller supplies a fresh rng at grading
    time, so no program can memorize these inputs in advance."""
    cases = [[], [rng.randint(-9, 9)], [4, 4, 4, 4],
             [rng.randint(-12, -1) for _ in range(rng.randint(2, 6))],
             [0, rng.randint(-9, 9), 0, rng.randint(-9, 9)]]
    while len(cases) < count:
        n = rng.randint(0, 9)
        cases.append([rng.randint(-15, 15) for _ in range(n)])
    return cases[:count]


def verify_fresh(node, task_name: str, rng: random.Random) -> Tuple[bool, float, int]:
    """Guardrail: champion-grade code must pass TWO independently generated
    fresh test batches, 100% each. Passing the fixed hidden cases alone is
    not enough — that is exactly how a lucky or memorized program would
    otherwise slip through. Returns (passed, fraction, evaluations_used)."""
    total_ok = total = 0
    for _ in range(2):
        for xs in fresh_inputs(rng):
            total += 1
            try:
                if _eval(node, list(xs)) == _ref(task_name, list(xs)):
                    total_ok += 1
            except Exception:
                pass
    frac = total_ok / max(1, total)
    return frac == 1.0, frac, total


def attempt_code_task(genome: Dict, task_name: str, rng: random.Random) -> Dict:
    """One organism, one coding task, one lifetime of program evolution.

    Search budget is *bought* with genes: code/abstraction/tool_use size the
    inner population; metabolic efficiency is billed by the engine per
    evaluation.  Returns dict with the best program found.
    """
    spec = task_spec(task_name)
    level = unlock_level(genome)
    if level < spec["min_level"]:
        return {"ok": False, "level": level, "evaluations": 0,
                "task": task_name, "code": None, "visible_score": 0.0,
                "hidden_score": 0.0, "fresh_score": 0.0, "reason": "primitives_not_unlocked"}
    budget_pop = int(10 + genome.get("code", 0) * 42 + genome.get("tool_use", 0) * 18)
    budget_gen = int(4 + genome.get("code", 0) * 12 + genome.get("abstraction", 0) * 6)
    budget_pop = min(budget_pop, 64)
    budget_gen = min(budget_gen, 18)

    # Seed the population with every simple primitive the organism knows —
    # learned building blocks — plus random trees.
    population = []
    seeds = [("sum_xs",), ("len_xs",), ("max_xs",), ("min_xs",), ("first_xs",), ("last_xs",)]
    if level >= 2:
        seeds += [("count_pos", ("xs",)), ("count_even", ("xs",))]
    if level >= 3:
        seeds += [("sum_list", ("filter_pos", ("xs",))),
                  ("sum_list", ("filter_even", ("xs",))),
                  ("sum_list", ("map_abs", ("xs",))) if level >= 4 else ("sum_list", ("xs",))]
    if level >= 4:
        seeds += [("sum_list", ("map_sq", ("xs",))),
                  ("mul", ("const2",), ("sum_list", ("filter_pos", ("xs",))))]
    population.extend(seeds)
    while len(population) < budget_pop:
        population.append(_random_tree(rng, level, "int", depth=3))

    evaluations = 0
    best, best_score = None, -1.0
    for _gen in range(budget_gen):
        scored = []
        for prog in population:
            s, ev = _evaluate(prog, spec)
            evaluations += ev
            scored.append((s, prog))
            if s > best_score:
                best_score, best = s, prog
        if best_score >= 1.0:
            break
        scored.sort(key=lambda t: t[0], reverse=True)
        elites = [p for _s, p in scored[:max(2, budget_pop // 6)]]
        population = list(elites)
        while len(population) < budget_pop:
            parent = rng.choice(scored[:max(3, budget_pop // 2)])[1]
            population.append(_mutate(parent, rng, level))

    passed, hidden_frac = grade_hidden(best, spec) if best else (False, 0.0)
    fresh_frac = 0.0
    if passed:
        # Guardrail gate 2: the fixed hidden cases are only the first gate.
        # The program must also pass two freshly generated held-out batches,
        # and that verification compute is billed to the organism as well.
        fresh_ok, fresh_frac, fresh_evals = verify_fresh(best, task_name, rng)
        evaluations += fresh_evals
        passed = fresh_ok
    return {"ok": passed, "level": level, "evaluations": evaluations,
            "task": task_name, "code": render_program(best) if best else None,
            "visible_score": best_score, "hidden_score": hidden_frac,
            "fresh_score": fresh_frac,
            "reason": ("passed_hidden_and_fresh_tests" if passed else
                       "failed_fresh_heldout_tests" if hidden_frac == 1.0 else
                       "failed_hidden_tests")}
