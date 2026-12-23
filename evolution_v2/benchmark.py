"""Held-out benchmark for frozen v2 brains (the gate that matters).

Two measurements, neither of which the sandbox can cheat:
  1. evaluate_phone — a frozen model executes every procedure it knows on
     inputs that were NEVER practice examples (fresh lists / held-out pools).
     Memorised example answers score zero here.
  2. try_new_family — a brain with a given blueprint is given practice
     examples for a task family it has never seen, a bounded practice
     budget (its own explore gene), and must then pass fresh inputs.
     This measures whether the blueprint supports *learning new jobs*,
     which is the phone use case.
"""
from __future__ import annotations
import copy
import random
from typing import Dict, List

from .brain import Brain
from .phone import PhoneBrain
from .sandbox import HARD_TASKS, MACHINE_TASKS, PROCEDURE_TASKS, get_machine_task, get_task


def heldout_inputs(name: str) -> List:
    """Fresh inputs for `name`, disjoint from its practice examples."""
    if name in PROCEDURE_TASKS:
        rng = random.Random(2024)
        fixed = [[3, -1, 4, 0, 2], [7], [-5, -6], [2, 4, 6, 8], []]
        gen = [[rng.randint(-12, 12) for _ in range(rng.randint(0, 8))]
               for _ in range(6)]
        return fixed + gen
    if name in HARD_TASKS:
        return list(HARD_TASKS[name]["tests"])
    return []


def evaluate_phone(phone: PhoneBrain) -> Dict:
    details: Dict[str, Dict] = {}
    tasks_passed = inputs_passed = inputs_total = steps = 0
    for name in sorted(phone.procedures):
        if name not in PROCEDURE_TASKS and name not in HARD_TASKS:
            continue
        ref, _ex, _t = get_task(name)
        inputs = heldout_inputs(name)
        okc = 0
        for x in inputs:
            v, st, ok = phone.run_procedure(name, copy.deepcopy(x))
            steps += st
            if ok and v == ref(copy.deepcopy(x)):
                okc += 1
        good = okc == len(inputs) and len(inputs) > 0
        details[name] = {"passed": okc, "total": len(inputs), "ok": good}
        tasks_passed += 1 if good else 0
        inputs_passed += okc
        inputs_total += len(inputs)
    for name in sorted(getattr(phone, "machine_programs", {})):
        if name not in MACHINE_TASKS:
            continue
        ref, _ex, test_pool = get_machine_task(name)
        okc = 0
        for x in test_pool:
            r = phone.run_machine_program(name, copy.deepcopy(x))
            steps += r.get("steps", 0)
            if r.get("status") == "ok" and r.get("output") == ref(copy.deepcopy(x)):
                okc += 1
        good = okc == len(test_pool) and len(test_pool) > 0
        details[f"machine:{name}"] = {"passed": okc, "total": len(test_pool), "ok": good}
        tasks_passed += 1 if good else 0
        inputs_passed += okc
        inputs_total += len(test_pool)
    total = len(details)
    return {
        "tasks_passed": tasks_passed, "tasks_total": total,
        "pass_rate": round(tasks_passed / total, 4) if total else 0.0,
        "inputs_passed": inputs_passed, "inputs_total": inputs_total,
        "steps": steps, "size_bytes": phone.size_bytes(),
        "details": details,
    }


def evaluate_frozen(frozen: Dict) -> Dict:
    return evaluate_phone(PhoneBrain(frozen))


# An unseen composition family: neither sandbox bank contains it. A brain
# must learn it from practice examples alone, then generalise.
NEW_FAMILY = {
    "name": "sum_even_squares",
    "ref": lambda xs: sum(x * x for x in xs if x % 2 == 0),
    "examples": [[1, 2, 3, 4], [-2, 5, 6], [], [3, 7]],
    "tests": [[2, 3, 4, 5, 6], [-4, 9, 10], [1, 3, 5]],
}


def try_new_family(blueprint: Dict, seed: int = 0) -> Dict:
    brain = Brain(blueprint, seed=seed)
    ex = [(list(x), NEW_FAMILY["ref"](list(x))) for x in NEW_FAMILY["examples"]]
    before = brain.activations
    learned = brain.learn_procedure(NEW_FAMILY["name"], ex)
    spent = brain.activations - before
    passed = 0
    if learned:
        for x in NEW_FAMILY["tests"]:
            v, _s, ok = brain.execute_procedure(NEW_FAMILY["name"], list(x))
            if ok and v == NEW_FAMILY["ref"](list(x)):
                passed += 1
    return {"learned": learned, "passed": passed,
            "total": len(NEW_FAMILY["tests"]),
            "activations_spent": spent,
            "ops": brain.procedures.get(NEW_FAMILY["name"])}
