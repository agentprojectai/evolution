"""Inner-computer gates: real execution feedback (fault burns), lifetime
machine-program learning, brain/phone interpreter agreement, sandbox
machine episodes + culture, and additive loading of pre-machine saves."""
import copy
import json
import unittest

from evolution_v2.brain import Brain
from evolution_v2.machine import execute_machine
from evolution_v2.phone import PhoneBrain
from evolution_v2.sandbox import WorldV2

CLAMP = [["load_in", "R0"], ["jump_if_neg", "R0", 4], ["jump", 6],
         ["const", "R1", 0], ["copy", "R0", "R1"], ["jump", 6],
         ["store_out", "R0"]]


def strong_blueprint(**over):
    bp = {"max_neurons": 240, "pattern_context": 3, "pattern_capacity": 512,
          "symbol_primitives": 16, "signal_length": 2, "vocab_capacity": 128,
          "procedure_capacity": 32, "procedure_steps": 4,
          "machine_registers": 4, "machine_memory": 16,
          "numeric_generalizer": 1.0, "learn_rate": 1.0, "plasticity": 1.0,
          "social": 0.9, "explore": 1.0, "metabolism": 0.5}
    bp.update(over)
    return bp


class MachineExecutionTests(unittest.TestCase):
    def test_control_flow_and_memory(self):
        for x, want in ((5, 5), (-3, 0), (0, 0)):
            r = execute_machine(CLAMP, x)
            self.assertEqual(r["status"], "ok")
            self.assertEqual(r["output"], want)
        prog = [["load_in", "R0"], ["store", "M3", "R0"], ["const", "R0", 0],
                ["load", "R1", "M3"], ["add", "R1", ["const", 1]],
                ["store_out", "R1"]]
        self.assertEqual(execute_machine(prog, 41)["output"], 42)

    def test_faults_are_feedback_not_crashes(self):
        div0 = [["load_in", "R0"], ["const", "R1", 0], ["div", "R0", "R1"],
                ["store_out", "R0"]]
        self.assertEqual(execute_machine(div0, 5)["fault"], "DIV_BURN")
        idx = [["load_in", "R0"], ["get", "R1", "R0", ["const", 99]],
               ["store_out", "R1"]]
        self.assertEqual(execute_machine(idx, [1, 2])["fault"], "INDEX_BURN")
        self.assertEqual(execute_machine([["jump", 0]], 1, fuel=10)["fault"],
                         "FUEL_BURN")
        self.assertEqual(execute_machine([["load_in", "R0"]], 1)["fault"], "NO_OUT")
        self.assertEqual(execute_machine([["bogus_op", "R0"]], 1)["fault"], "BAD_OP")
        typ = [["load_in", "R0"], ["add", "R0", ["const", 1]], ["store_out", "R0"]]
        self.assertEqual(execute_machine(typ, "text")["fault"], "TYPE_BURN")
        badmem = [["load", "R0", "M99"], ["store_out", "R0"]]
        self.assertEqual(execute_machine(badmem, 1)["fault"], "BAD_MEM")


class MachineLearningTests(unittest.TestCase):
    def test_learns_machine_programs_by_trial(self):
        brain = Brain(strong_blueprint(), seed=81)
        ex = [([1, 2, 3], 6), ([4, -1], 3), ([], 0), ([10, 20], 30)]
        self.assertTrue(brain.learn_machine_program("m_sum", [(list(x), y) for x, y in ex]))
        r = brain.execute_machine_program("m_sum", [5, 5, 5])
        self.assertEqual((r["status"], r["output"]), ("ok", 15))
        ex2 = [([1, -2, 3], 4), ([-5], 0), ([2, 3], 5)]
        self.assertTrue(brain.learn_machine_program("m_pos", [(list(x), y) for x, y in ex2]))
        self.assertEqual(brain.execute_machine_program("m_pos", [10, -1, 2])["output"], 12)

    def test_repair_broken_machine_program(self):
        brain = Brain(strong_blueprint(), seed=82)
        broken = [["load_in", "R0"], ["sum_all", "R1", "R0"], ["store_out", "R1"]]
        ex = [([1, -2, 3], 4), ([-5], 0), ([2, 3], 5)]
        self.assertTrue(brain.repair_machine_program(
            "m_pos", broken, [(list(x), y) for x, y in ex]))
        self.assertEqual(brain.execute_machine_program("m_pos", [10, -1, 2])["output"], 12)

    def test_copied_program_must_validate(self):
        brain = Brain(strong_blueprint(), seed=83)
        good = [["load_in", "R0"], ["mul", "R0", ["const", 2]], ["store_out", "R0"]]
        ex = [(3, 6), (-4, -8)]
        self.assertTrue(brain.learn_machine_from_demo("m_dbl", good, ex))
        bad = [["load_in", "R0"], ["add", "R0", ["const", 2]], ["store_out", "R0"]]
        self.assertFalse(brain.learn_machine_from_demo("m_bad", bad, ex))

    def test_neurons_include_machine_programs(self):
        brain = Brain(strong_blueprint(), seed=84)
        before = brain.neurons
        brain.learn_machine_from_demo(
            "m_dbl", [["load_in", "R0"], ["mul", "R0", ["const", 2]],
                      ["store_out", "R0"]], [(3, 6)])
        self.assertGreater(brain.neurons, before)


class PhoneMachineTests(unittest.TestCase):
    def test_phone_interpreter_matches_brain(self):
        brain = Brain(strong_blueprint(), seed=85)
        ex = [([1, 2, 3], 6), ([4, -1], 3)]
        self.assertTrue(brain.learn_machine_program("m_sum", [(list(x), y) for x, y in ex]))
        brain.machine_programs["m_clamp"] = copy.deepcopy(CLAMP)
        phone = PhoneBrain(json.loads(json.dumps(brain.freeze())))
        for x in ([5, 5, 5], [], [7]):
            a = brain.execute_machine_program("m_sum", list(x))
            b = phone.run_machine_program("m_sum", list(x))
            self.assertEqual((a["status"], a["output"], a["fault"]),
                             (b["status"], b["output"], b["fault"]))
        for x in (5, -3):
            b = phone.run_machine_program("m_clamp", x)
            self.assertEqual((b["status"], b["output"]),
                             ("ok", max(x, 0)))
        self.assertIn("m_sum", phone.info()["machine_programs"])


class SandboxMachineTests(unittest.TestCase):
    def test_machine_episodes_and_culture(self):
        cfg = {"seed": 21, "initial_population": 28, "carrying_capacity": 36}
        world = WorldV2(cfg, seed=21)
        rows = world.run_generations(3)
        for row in rows:
            self.assertIn("machine_faults", row)
            self.assertIn("machine_wins", row)
            self.assertIn("culture_machine_programs", row)
        # at least one agent learned to program its computer in its lifetime
        self.assertTrue(any(a["brain"].machine_programs for a in world.agents))

    def test_old_save_without_machine_fields_loads(self):
        cfg = {"seed": 22, "initial_population": 12, "carrying_capacity": 16}
        world = WorldV2(cfg, seed=22)
        state = world.to_state()
        for a in state["agents"]:  # simulate a pre-machine save
            a["blueprint"].pop("machine_registers", None)
            a["blueprint"].pop("machine_memory", None)
            a["brain"].pop("machine_programs", None)
        loaded = WorldV2.from_state(state, seed=22)
        for a in loaded.agents:
            self.assertIn("machine_registers", a["blueprint"])
            self.assertEqual(a["brain"].machine_programs, {})
        loaded.run_generations(1)  # and it keeps living


if __name__ == "__main__":
    unittest.main()
