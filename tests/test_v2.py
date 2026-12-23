"""v2 gate tests (see V2_DESIGN.md): blueprint knows nothing, lifetime
learning wires knowledge in, culture transfers it, freeze runs on its own."""
import json
import random
import unittest

from evolution_v2.blueprint import (FLOAT_FIELDS, INT_FIELDS, crossover,
                                    initial_blueprint, mutate,
                                    validate_blueprint)
from evolution_v2.brain import Brain
from evolution_v2.phone import PhoneBrain
from evolution_v2.sandbox import WorldV2, task_examples


def strong_blueprint(**over):
    bp = {"max_neurons": 240, "pattern_context": 3, "pattern_capacity": 512,
          "symbol_primitives": 16, "signal_length": 2, "vocab_capacity": 128,
          "procedure_capacity": 32, "procedure_steps": 4,
          "numeric_generalizer": 1.0, "learn_rate": 1.0, "plasticity": 1.0,
          "social": 0.9, "explore": 1.0, "metabolism": 0.5}
    bp.update(over)
    return bp


class BlueprintGateTests(unittest.TestCase):
    def test_blueprint_contains_no_knowledge(self):
        bp = initial_blueprint(random.Random(1))
        self.assertEqual(set(bp), set(INT_FIELDS) | set(FLOAT_FIELDS))
        self.assertTrue(validate_blueprint(bp))

    def test_mutation_and_crossover_stay_valid(self):
        rng = random.Random(2)
        a, b = initial_blueprint(rng), initial_blueprint(rng)
        for _ in range(50):
            self.assertTrue(validate_blueprint(mutate(crossover(a, b, rng), rng)))

    def test_newborn_knows_nothing(self):
        brain = Brain(strong_blueprint(), seed=7)
        pred, expert, _ = brain.predict_next([4, 9, 9])  # unseen pattern start
        self.assertEqual(expert, "guess")
        self.assertIsNone(brain.decode((1, 2)))
        self.assertEqual(brain.execute_procedure("sum_list", [1, 2]), (None, 0, False))
        self.assertEqual(brain.neurons, 8)


class LifetimeLearningTests(unittest.TestCase):
    def test_pattern_learning_and_numeric_generalisation(self):
        brain = Brain(strong_blueprint(), seed=11)
        for start in (0, 100, -50):
            brain.observe_sequence([start + 2 * i for i in range(10)])
        pred, expert, _ = brain.predict_next([500, 502, 504])  # never seen start
        self.assertEqual(pred, 506)
        self.assertEqual(expert, "delta")

    def test_exact_only_blueprint_cannot_generalise(self):
        brain = Brain(strong_blueprint(numeric_generalizer=0.0), seed=12)
        for start in (0, 100, -50):
            brain.observe_sequence([start + 2 * i for i in range(10)])
        pred, _expert, _ = brain.predict_next([500, 502, 504])
        self.assertNotEqual(pred, 506)  # only memorised transitions available

    def test_neurons_grow_then_prune(self):
        brain = Brain(strong_blueprint(pattern_capacity=512), seed=13)
        start = brain.neurons
        for s in range(12):
            brain.observe_sequence([s * 10 + i for i in range(12)])
        self.assertGreater(brain.neurons, start)
        before = brain.neurons
        removed = brain.prune_idle()
        self.assertGreater(removed, 0)
        self.assertLess(brain.neurons, before)

    def test_language_meanings_are_invented_not_innate(self):
        a = Brain(strong_blueprint(), seed=21)
        b = Brain(strong_blueprint(), seed=99)
        sig_a = a.learn_from_event("food")
        sig_b = b.learn_from_event("food")
        self.assertNotEqual(sig_a, sig_b)  # same blueprint, different languages
        self.assertEqual(a.decode(sig_a), "food")
        self.assertEqual(b.decode(sig_b), "food")
        # teaching: b can learn a's word by association, then speaks it back
        b.associate_signal(sig_a, "food")
        self.assertEqual(b.encode("food"), sig_a)

    def test_procedure_learned_in_life_executes_on_new_input(self):
        brain = Brain(strong_blueprint(), seed=31)
        ok = brain.learn_procedure("sum_squares", task_examples("sum_squares"))
        self.assertTrue(ok)
        v, _steps, good = brain.execute_procedure("sum_squares", [3, -1, 2])
        self.assertTrue(good)
        self.assertEqual(v, 14)
        self.assertLessEqual(len(brain.procedures["sum_squares"]), 4)

    def test_procedure_copied_from_teacher_is_verified(self):
        teacher = Brain(strong_blueprint(), seed=32)
        self.assertTrue(teacher.learn_procedure("count_even", task_examples("count_even")))
        student = Brain(strong_blueprint(), seed=33)
        ops = teacher.procedures["count_even"]
        self.assertTrue(student.learn_procedure_from_demo(
            "count_even", ops, task_examples("count_even")))
        self.assertEqual(student.execute_procedure("count_even", [1, 2, 3, 4])[0], 2)
        # a broken demo is rejected, not memorised
        self.assertFalse(student.learn_procedure_from_demo(
            "bogus", ["sum"], task_examples("count_even")))


class PhoneFreezeTests(unittest.TestCase):
    def test_frozen_model_runs_standalone(self):
        brain = Brain(strong_blueprint(), seed=41)
        for start in (0, 50):
            brain.observe_sequence([start + 3 * i for i in range(8)])
        sig = brain.learn_from_event("danger")
        self.assertTrue(brain.learn_procedure("positive_sum", task_examples("positive_sum")))
        frozen = json.loads(json.dumps(brain.freeze()))  # must survive JSON
        phone = PhoneBrain(frozen)
        self.assertEqual(phone.predict_next([900, 903, 906]), 909)
        self.assertEqual(phone.decode(sig), "danger")
        self.assertEqual(phone.encode("danger"), sig)
        v, _s, ok = phone.run_procedure("positive_sum", [5, -2, 7])
        self.assertTrue(ok)
        self.assertEqual(v, 12)
        self.assertGreater(phone.size_bytes(), 0)
        self.assertIn("positive_sum", phone.info()["procedures_known"])

    def test_phone_module_has_no_sandbox_imports(self):
        with open("evolution_v2/phone.py") as fh:
            imports = [l for l in fh.read().splitlines()
                       if l.startswith(("import ", "from "))]
        joined = " ".join(imports)
        self.assertNotIn("sandbox", joined)
        self.assertNotIn("brain", joined)
        self.assertNotIn("evolution.", joined)


class SandboxTests(unittest.TestCase):
    def test_many_agents_interact_and_evolve(self):
        cfg = {"seed": 5, "initial_population": 24, "carrying_capacity": 32}
        world = WorldV2(cfg, seed=5)
        rows = world.run_generations(2)
        self.assertEqual(world.generation, 2)
        self.assertEqual(len(rows), 2)
        self.assertGreater(len(world.agents), 0)
        ids = [a["id"] for a in world.agents]
        self.assertEqual(len(ids), len(set(ids)))  # unique ids in one world
        learned = 0
        for a in world.agents:
            # genes stay knowledge-free even after a lifetime in the world
            self.assertEqual(set(a["blueprint"]), set(INT_FIELDS) | set(FLOAT_FIELDS))
            b = a["brain"]
            if b.pattern_exact or b.meaning_to_signal or b.procedures:
                learned += 1
        self.assertGreater(learned, 0)  # lifetime experience really wired in
        self.assertGreater(len(world.culture["lexicon"]), 0)  # shared language formed


if __name__ == "__main__":
    unittest.main()
