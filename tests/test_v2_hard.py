"""Completion-gate tests: text/dict tools, bug repair, held-out benchmark,
and the v2 website snapshot builder."""
import unittest

from evolution_v2.benchmark import evaluate_phone, try_new_family
from evolution_v2.brain import Brain, execute_ops
from evolution_v2.phone import PhoneBrain, _execute_ops
from evolution_v2.report import build_v2_dashboard
from evolution_v2.sandbox import WorldV2, task_examples


def strong_blueprint(**over):
    bp = {"max_neurons": 240, "pattern_context": 3, "pattern_capacity": 512,
          "symbol_primitives": 16, "signal_length": 2, "vocab_capacity": 128,
          "procedure_capacity": 32, "procedure_steps": 4,
          "numeric_generalizer": 1.0, "learn_rate": 1.0, "plasticity": 1.0,
          "social": 0.9, "explore": 1.0, "metabolism": 0.5}
    bp.update(over)
    return bp


class HardToolTests(unittest.TestCase):
    # brain.execute_ops and the phone runtime must agree exactly
    SYNC_CASES = [
        (["split_words", "len"], "one two three", 3),
        (["split_words", "map_first"], "red fox", ["r", "f"]),
        (["split_words", "map_len", "max"], "a enormous cat", 8),
        (["values", "sum"], {"a": 2, "b": 3}, 5),
        (["keys", "len"], {"a": 1}, 1),
        (["upper"], "mixED", "MIXED"),
        (["count_vowels"], "education", 5),
        (["split_words", "upper", "join_space"], "hi there", "HI THERE"),
    ]

    def test_brain_and_phone_execute_identically(self):
        for ops, x, expected in self.SYNC_CASES:
            v, _s, ok = execute_ops(ops, x)
            self.assertTrue(ok, ops)
            self.assertEqual(v, expected, ops)
            pv, _ps, pok = _execute_ops(ops, x)
            self.assertTrue(pok, ops)
            self.assertEqual(pv, expected, ops)

    def test_learn_text_procedure_in_lifetime(self):
        brain = Brain(strong_blueprint(), seed=51)
        self.assertTrue(brain.learn_procedure("word_count", task_examples("word_count")))
        self.assertEqual(brain.execute_procedure("word_count", "fresh unseen words here")[0], 4)

    def test_learn_dict_procedure_in_lifetime(self):
        brain = Brain(strong_blueprint(), seed=52)
        self.assertTrue(brain.learn_procedure("total_values", task_examples("total_values")))
        self.assertEqual(brain.execute_procedure("total_values", {"new": 10, "job": 7})[0], 17)


class BugRepairTests(unittest.TestCase):
    def test_repair_broken_procedure(self):
        brain = Brain(strong_blueprint(), seed=53)
        broken = ["filter_pos", "sum"]  # double_positive with the doubling lost
        self.assertTrue(brain.repair_procedure("double_positive", broken,
                                               task_examples("double_positive")))
        v, _s, ok = brain.execute_procedure("double_positive", [2, -1, 3])
        self.assertTrue(ok)
        self.assertEqual(v, 10)

    def test_repair_wrong_type_procedure(self):
        brain = Brain(strong_blueprint(), seed=54)
        # sum_squares bug returns the mapped list instead of its sum
        self.assertTrue(brain.repair_procedure("sum_squares", ["map_sq"],
                                               task_examples("sum_squares")))
        self.assertEqual(brain.execute_procedure("sum_squares", [3, -1, 2])[0], 14)


class BenchmarkTests(unittest.TestCase):
    def test_heldout_evaluation_of_frozen_brain(self):
        brain = Brain(strong_blueprint(), seed=61)
        brain.learn_procedure_from_demo("sum_squares", ["map_sq", "sum"],
                                        task_examples("sum_squares"))
        brain.learn_procedure_from_demo("word_count", ["split_words", "len"],
                                        task_examples("word_count"))
        result = evaluate_phone(PhoneBrain(brain.freeze()))
        self.assertEqual(result["tasks_passed"], 2)
        self.assertEqual(result["pass_rate"], 1.0)
        self.assertEqual(result["inputs_passed"], result["inputs_total"])
        self.assertGreater(result["size_bytes"], 0)

    def test_newborn_benchmark_is_zero(self):
        brain = Brain(strong_blueprint(), seed=62)
        self.assertEqual(evaluate_phone(PhoneBrain(brain.freeze()))["tasks_passed"], 0)

    def test_new_family_learned_from_practice_only(self):
        out = try_new_family(strong_blueprint(), seed=63)
        self.assertTrue(out["learned"], out)
        self.assertEqual(out["passed"], out["total"])


class V2ReportTests(unittest.TestCase):
    def test_dashboard_data_shape(self):
        cfg = {"seed": 9, "initial_population": 20, "carrying_capacity": 28}
        world = WorldV2(cfg, seed=9)
        world.run_generations(2)
        data = build_v2_dashboard(world)
        self.assertEqual(data["format"], "v2-dashboard/1")
        self.assertEqual(data["generation"], 2)
        self.assertGreater(data["summary"]["culture_words"], 0)
        self.assertIsNotNone(data["best_blueprint"])
        self.assertIn("benchmark", data["phone"])
        self.assertGreater(len(data["history"]), 0)


if __name__ == "__main__":
    unittest.main()
