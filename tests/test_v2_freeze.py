"""Freeze-lifetime gates: Python/C++ are taught only at freeze time
(blueprint untouched, sandbox stays pure), renderers emit real runnable
Python/C++, and all autonomous compute is ARM + restarter-guarded."""
import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from evolution_v2.brain import Brain
from evolution_v2.language_curriculum import teach_languages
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


def taught_brain():
    brain = Brain(strong_blueprint(), seed=71)
    brain.learn_procedure_from_demo("sum_squares", ["map_sq", "sum"],
                                    task_examples("sum_squares"))
    brain.learn_procedure_from_demo("word_count", ["split_words", "len"],
                                    task_examples("word_count"))
    brain.learn_procedure_from_demo("total_values", ["values", "sum"],
                                    task_examples("total_values"))
    return brain


class FreezeLanguageTests(unittest.TestCase):
    def test_sandbox_brain_has_no_languages_until_freeze(self):
        brain = taught_brain()
        self.assertEqual(brain.learned_languages, {})  # pure Route-A life

    def test_teaching_touches_knowledge_not_blueprint(self):
        brain = taught_brain()
        before_bp = copy.deepcopy(brain.blueprint)
        stats = teach_languages(brain)
        self.assertEqual(brain.blueprint, before_bp)
        self.assertTrue(stats["blueprint_unchanged"])
        self.assertEqual(stats["procedures_taught"], 3)
        self.assertEqual(stats["python"], 3)
        self.assertEqual(stats["cpp"], 3)
        frozen = json.loads(json.dumps(brain.freeze()))
        self.assertIn("sum_squares", frozen["learned_languages"])
        self.assertIn("python", frozen["learned_languages"]["sum_squares"])

    def test_frozen_phone_emits_runnable_python(self):
        brain = taught_brain()
        teach_languages(brain)
        phone = PhoneBrain(json.loads(json.dumps(brain.freeze())))
        src = phone.render_python("sum_squares")
        ns = {}
        exec(src, ns)
        self.assertEqual(ns["sum_squares"]([3, -1, 2]), 14)
        src2 = phone.render_python("total_values")
        ns2 = {}
        exec(src2, ns2)
        self.assertEqual(ns2["total_values"]({"new": 10, "job": 7}), 17)
        self.assertIn("arm64", phone.info()["target"])
        self.assertIn("sum_squares", phone.info()["python_procedures"])

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_frozen_phone_emits_runnable_cpp(self):
        brain = taught_brain()
        teach_languages(brain)
        phone = PhoneBrain(json.loads(json.dumps(brain.freeze())))
        src = phone.render_cpp("sum_squares")
        self.assertIn("long long sum_squares", src)
        with tempfile.TemporaryDirectory() as td:
            cpp = os.path.join(td, "prog.cpp")
            exe = os.path.join(td, "prog")
            with open(cpp, "w") as fh:
                fh.write(src + "\nint main(){ std::vector<long long> xs{3,-1,2};"
                               " std::cout << sum_squares(xs); return 0; }\n")
            subprocess.run(["g++", "-std=c++17", "-O1", cpp, "-o", exe],
                           check=True, capture_output=True, timeout=60)
            out = subprocess.run([exe], check=True, capture_output=True,
                                 text=True, timeout=10).stdout
            self.assertEqual(out.strip(), "14")

    def test_evolved_sandbox_agents_stay_language_free(self):
        cfg = {"seed": 11, "initial_population": 16, "carrying_capacity": 24}
        world = WorldV2(cfg, seed=11)
        world.run_generations(1)
        for a in world.agents:
            self.assertEqual(a["brain"].learned_languages, {})


class ArmAndRestarterTests(unittest.TestCase):
    def test_v2_workflows_execute_arm64(self):
        for path in (".github/workflows/evolution-v2.yml",
                     ".github/workflows/evolution-v2-restarter.yml"):
            with open(path) as fh:
                text = fh.read()
            self.assertIn("--platform linux/arm64", text, path)
            self.assertNotIn("ubuntu-24.04-arm", text, path)  # rejected at startup (run 51333848996)

    def test_v1_has_no_autonomous_compute(self):
        with open(".github/workflows/evolution.yml") as fh:
            text = fh.read()
        self.assertNotIn("cron:", text)
        self.assertNotIn("\n  schedule:", text)
        self.assertNotIn("\n  push:", text)

    def test_restarter_resumes_from_saved_state(self):
        with open(".github/workflows/evolution-v2-restarter.yml") as fh:
            text = fh.read()
        self.assertIn('cron: "*/5 * * * *"', text)
        self.assertIn("v2_world/state.json", text)  # starts where it stopped
        self.assertIn("run_v2_local.py", text)


if __name__ == "__main__":
    unittest.main()
