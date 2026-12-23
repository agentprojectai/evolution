import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolution import genome as G
from evolution.code_solver import attempt_code_task, unlock_level
from evolution.engine import World, load_config
from evolution.tasks import make_sequence_task, sequence_score, solve_sequence


def smart_genome(**over):
    g = {k: 0.0 for k in G.GENES}
    g.update({"metabolism": 0.9, "perception": 0.8, "learning": 0.9, "memory": 0.9,
              "planning": 0.9, "abstraction": 0.9, "language": 0.8, "code": 0.95,
              "tool_use": 0.9, "curiosity": 0.5, "robustness": 0.8, "fertility": 0.8,
              "sociality": 0.8})
    g.update(over)
    return g


class GenomeTests(unittest.TestCase):
    def test_initial_genome_has_no_intelligence(self):
        rng = random.Random(1)
        for _ in range(50):
            g = G.initial_genome(rng)
            d = G.derived(g)
            self.assertEqual(g["code"], 0.0)
            self.assertEqual(g["abstraction"], 0.0)
            self.assertEqual(d["stage"], 0)
            self.assertLess(d["intelligence"], 0.08)

    def test_mutation_clamps(self):
        rng = random.Random(2)
        g = G.initial_genome(rng)
        for _ in range(200):
            g = G.mutate(g, rng, rate=1.0, scale=0.5, macromutation_rate=0.5)
            for v in g.values():
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)

    def test_smart_genome_stage(self):
        d = G.derived(smart_genome())
        self.assertGreaterEqual(d["stage"], 5)
        self.assertGreater(d["intelligence"], 0.7)


class SolverTests(unittest.TestCase):
    def test_dumb_cannot_solve_hard_sequence_smart_can(self):
        rng = random.Random(3)
        # alternating-diff sequence: dumb model must miss, smart must hit
        shown = [2, 5, 4, 7, 6, 9]
        answer = [8, 11, 10]
        dumb = G.initial_genome(random.Random(4))
        pred_d, _ = solve_sequence(shown, dumb, random.Random(5))
        self.assertLess(sequence_score(pred_d, answer), 0.99)
        pred_s, _ = solve_sequence(shown, smart_genome(), random.Random(5))
        self.assertEqual(pred_s, answer)

    def test_code_solver_high_genes_writes_working_code(self):
        rng = random.Random(6)
        result = attempt_code_task(smart_genome(), "sum_squares", rng)
        self.assertTrue(result["ok"], result)
        self.assertIn("def solve(xs):", result["code"])
        ns = {}
        exec(result["code"], ns)
        self.assertEqual(ns["solve"]([1, 2, 3]), 14)

    def test_code_solver_locked_without_genes(self):
        g = G.initial_genome(random.Random(7))
        self.assertEqual(unlock_level(g), 0)
        # advanced tasks need primitives this genome has not evolved
        result = attempt_code_task(g, "sum_squares", random.Random(7))
        self.assertEqual(result["evaluations"], 0)
        self.assertFalse(result["ok"])


class WorldTests(unittest.TestCase):
    def test_world_evolves_and_stays_bounded(self):
        cfg = load_config()
        cfg["initial_population"] = 60
        cfg["carrying_capacity"] = 90
        cfg["grid_size"] = 24
        world = World(cfg, seed=11)
        start_intel = sum(G.derived(o["genome"])["intelligence"] for o in world.organisms) / len(world.organisms)
        rows = world.run_generations(12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(world.generation, 12)
        self.assertLessEqual(len(world.organisms), cfg["carrying_capacity"])
        self.assertGreater(len(world.organisms), 0)
        # energy is a hard currency: nobody alive has energy <= 0
        for o in world.organisms:
            self.assertGreater(o["energy"], 0)
        # selection pressure exists: intelligence should not be worse than genesis by much
        end_intel = sum(G.derived(o["genome"])["intelligence"] for o in world.organisms) / len(world.organisms)
        self.assertGreaterEqual(end_intel, start_intel - 0.01)

    def test_state_round_trip(self):
        cfg = load_config()
        cfg["initial_population"] = 30
        cfg["carrying_capacity"] = 45
        cfg["grid_size"] = 16
        world = World(cfg, seed=12)
        world.run_generations(3)
        state = world.to_state()
        world2 = World.from_state(state, seed=99)
        self.assertEqual(world2.generation, world.generation)
        self.assertEqual(len(world2.organisms), len(world.organisms))
        ids = [o["id"] for o in world2.organisms]
        self.assertEqual(len(ids), len(set(ids)))



class CloudflareHostingTests(unittest.TestCase):
    def test_wrangler_points_at_docs(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        wrangler = open(os.path.join(root, "wrangler.toml")).read()
        self.assertIn('pages_build_output_dir = "./docs"', wrangler)
        # Workers Builds path (`wrangler deploy`): worker entry + assets dir
        self.assertIn('main = "worker.js"', wrangler)
        self.assertIn('directory = "./docs"', wrangler)
        self.assertIn('binding = "STATIC_ASSETS"', wrangler)
        self.assertTrue(os.path.exists(os.path.join(root, "worker.js")))
        self.assertTrue(os.path.exists(os.path.join(root, "docs", "index.html")))

    def test_headers_make_snapshot_nocache(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        headers = open(os.path.join(root, "dashboard", "_headers")).read()
        self.assertIn("/dashboard_data.json", headers)
        self.assertIn("no-cache", headers)


if __name__ == "__main__":
    unittest.main()
