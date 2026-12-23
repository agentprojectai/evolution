"""Cognitive 'lab work' organisms can sell to the environment for energy.

These are real solvers whose behaviour is *caused* by the genome — a stage-0
cell physically cannot represent a second-order pattern, cannot search a maze
deeper than its planning depth, etc.  Every solver returns the number of
internal steps it actually used, and the engine bills the organism for those
steps (thinking tokens), divided by metabolic efficiency.  Wasteful thinkers
therefore go bankrupt; efficient thinkers profit.

Reward tiers unlock as the population's average intelligence rises (the
'Red Queen' curriculum): the world economy starts paying only for foraging,
then pays for prediction, planning, and finally for writing correct code.
"""
from __future__ import annotations
import random
from typing import Dict, List, Tuple

from .genome import derived


# ---------------------------------------------------------------- sequences
def make_sequence_task(rng: random.Random, difficulty: float) -> Dict:
    """Return {shown, answer, rule} — harder rules need more abstraction.

    Guardrail: sequence length is redrawn every attempt (8..12 terms), so
    no lineage can specialize on one fixed puzzle shape."""
    length = rng.randint(8, 12)
    kind = rng.choice(
        ["constant_diff", "constant_diff", "alternating_diff",
         "second_diff", "fib_like"] if difficulty > 0.25 else
        ["constant_diff", "constant_diff", "alternating_diff"])
    if kind == "constant_diff":
        a, d = rng.randint(1, 9), rng.randint(-3, 5)
        seq = [a + d * i for i in range(length)]
    elif kind == "alternating_diff":
        a, d1, d2 = rng.randint(1, 9), rng.randint(1, 4), rng.randint(-4, 0)
        seq = [a]
        for i in range(length - 1):
            seq.append(seq[-1] + (d1 if i % 2 == 0 else d2))
    elif kind == "second_diff":
        a, d, dd = rng.randint(1, 6), rng.randint(0, 3), rng.randint(1, 2)
        seq = [a]
        cur = d
        for _ in range(length - 1):
            cur += dd
            seq.append(seq[-1] + cur)
    else:  # fib_like
        a, b = rng.randint(1, 4), rng.randint(1, 5)
        seq = [a, b]
        while len(seq) < length:
            seq.append(seq[-1] + seq[-2])
    return {"shown": seq[:-3], "answer": seq[-3:], "rule": kind}


def solve_sequence(shown, genome, rng=None):
    """Predict the next 3 numbers using only what the genome affords.

    Models are nested by abstraction gene; the organism picks the model that
    best back-tests on the shown terms, with reliability scaled by learning.
    Returns (predictions, internal_steps)."""
    d = derived(genome)
    slots = max(2, d["memory_slots"])
    hist = list(shown[-slots:])
    steps = len(hist)
    if len(hist) < 2:
        return [hist[-1]] * 3, steps

    def nxt_last(h): return h[-1]
    def nxt_diff(h):
        return h[-1] + (h[-1] - h[-2])
    def nxt_alt(h):
        if len(h) < 3: return nxt_diff(h)
        d_prev = h[-2] - h[-3]
        return h[-1] + d_prev
    def nxt_second(h):
        if len(h) < 4: return nxt_diff(h)
        return h[-1] + (h[-1] - h[-2]) + ((h[-1] - h[-2]) - (h[-2] - h[-3]))
    def nxt_fib(h):
        return h[-1] + h[-2] if len(h) >= 2 else h[-1]

    def gen(model, h, n=3):
        out, cur = [], list(h)
        for _ in range(n):
            v = model(cur)
            out.append(v); cur.append(v)
        return out

    models = [nxt_last, nxt_diff]
    ab = genome.get("abstraction", 0)
    if ab > 0.04 and slots >= 3: models.append(nxt_alt)
    if ab > 0.14 and slots >= 4: models.append(nxt_second)
    if ab > 0.28 and slots >= 3: models.append(nxt_fib)

    # back-test every representable model on the observed tail
    best_model, best_err = nxt_diff, float("inf")
    for m in models:
        err = 0.0
        positions = 0
        for i in range(3, len(hist)):
            steps += 1
            err += abs(m(hist[:i]) - hist[i]); positions += 1
        if positions: err /= positions
        if err < best_err:
            best_err, best_model = err, m
    learn = genome.get("learning", 0)
    if rng is not None and rng.random() > learn:
        chosen = nxt_diff  # unreliable learner falls back to the simplest rule
    else:
        chosen = best_model
    return gen(chosen, hist), steps


def sequence_score(pred: List[int], answer: List[int]) -> float:
    if not answer:
        return 0.0
    err = sum(abs(p - a) for p, a in zip(pred, answer)) / (3 * max(1, sum(abs(a) for a in answer) / len(answer)))
    return max(0.0, 1.0 - err)


# -------------------------------------------------------------- arithmetic
def make_arithmetic_task(rng: random.Random, difficulty: float) -> Dict:
    # Guardrail: operand ranges widen as the population improves, so there
    # is no fixed set of numbers for a lineage to specialize on.
    hi_a, hi_b, hi_c = (9, 9, 9) if difficulty < 0.3 else (19, 12, 9) if difficulty < 0.6 else (39, 25, 19)
    a, b, c = rng.randint(2, hi_a), rng.randint(2, hi_b), rng.randint(2, hi_c)
    ops = [rng.choice(["+", "-", "*"]), rng.choice(["+", "-", "*"])]
    if difficulty < 0.3:
        ops = [rng.choice(["+", "-"]), rng.choice(["+", "-"])]
    expr = f"{a} {ops[0]} {b} {ops[1]} {c}"
    answer = eval(expr)
    # steps needed: 2 operations, '*' binds first -> needs planning to reorder
    return {"expr": expr, "answer": answer, "a": a, "b": b, "c": c, "ops": ops}


def solve_arithmetic(task: Dict, genome: Dict) -> Tuple[float, int]:
    """Search depth = planning_depth.  Depth 0: guesses first op only.
    Depth >=1: left-to-right.  Depth >=2 (or abstraction): precedence."""
    depth = derived(genome)["planning_depth"]
    a, b, c, ops = task["a"], task["b"], task["c"], task["ops"]
    steps = 1

    def apply(x, op, y):
        return x + y if op == "+" else x - y if op == "-" else x * y

    if depth == 0:
        return float(apply(a, ops[0], b)), steps
    steps += 1
    if ("*" in ops and genome.get("abstraction", 0) + depth * 0.09 < 0.30):
        return float(apply(apply(a, ops[0], b), ops[1], c)), steps
    steps += 1
    # proper precedence
    terms = [a, b, c]
    if ops[0] == "*":
        terms = [a * b, c]
        res = apply(terms[0], ops[1], terms[1])
    elif ops[1] == "*":
        res = apply(a, ops[0], b * c)
    else:
        res = apply(apply(a, ops[0], b), ops[1], c)
    return float(res), steps


# -------------------------------------------------------------------- maze
def make_maze(rng: random.Random, size: int = None) -> Dict:
    """Grid with walls; start (0,0), goal (size-1,size-1).

    Guardrail: maze size is drawn fresh per attempt (7..13) so planners
    cannot specialize on one fixed puzzle shape."""
    if size is None:
        size = rng.choice([7, 8, 9, 10, 11, 13])
    walls = set()
    for x in range(size):
        for y in range(size):
            if rng.random() < 0.22 and (x, y) not in [(0, 0), (size - 1, size - 1)]:
                walls.add((x, y))
    return {"size": size, "walls": walls, "start": (0, 0), "goal": (size - 1, size - 1)}


def solve_maze(maze: Dict, genome: Dict) -> Tuple[float, int]:
    """Breadth-first search with an expansion budget bought by planning
    depth (+ tool_use).  Budget exhausted -> score by progress to goal."""
    d = derived(genome)
    budget = 6 + d["planning_depth"] * 22 + int(genome.get("tool_use", 0) * 40)
    size, walls, goal = maze["size"], maze["walls"], maze["goal"]
    dist = {maze["start"]: 0}
    parent = {maze["start"]: None}
    frontier = [maze["start"]]
    steps = 0
    found = False
    while frontier and steps < budget:
        nxt = []
        for (x, y) in frontier:
            steps += 1
            if (x, y) == goal:
                found = True
                nxt = []
                break
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                n = (x + dx, y + dy)
                if 0 <= n[0] < size and 0 <= n[1] < size and n not in walls and n not in dist:
                    dist[n] = dist[(x, y)] + 1
                    parent[n] = (x, y)
                    nxt.append(n)
        frontier = nxt
    if found:
        return 1.0, steps
    if not dist:
        return 0.0, steps
    best = min(dist, key=lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1]))
    prog = 1.0 - (abs(best[0] - goal[0]) + abs(best[1] - goal[1])) / (2 * (size - 1))
    return max(0.0, prog * 0.6), steps


def curriculum_tier(avg_intelligence: float) -> int:
    """Which cognitive markets are open, given how smart the population is."""
    if avg_intelligence > 0.45:
        return 3   # code-writing market open
    if avg_intelligence > 0.28:
        return 2   # hard sequences + mazes + arithmetic with precedence
    if avg_intelligence > 0.13:
        return 1   # basic prediction / planning paid
    return 0       # only foraging pays
