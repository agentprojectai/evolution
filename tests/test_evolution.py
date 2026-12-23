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


class TinyBrainTests(unittest.TestCase):
    def test_brain_config_scales_with_genes(self):
        from evolution.tiny_brain import brain_config
        fresh = brain_config(G.initial_genome(random.Random(1)))
        smart = brain_config(smart_genome())
        self.assertLess(fresh["vocab_cap"], smart["vocab_cap"])
        self.assertLess(fresh["context"], smart["context"])
        self.assertLess(fresh["hidden"], smart["hidden"])

    def test_brain_learns_toy_language(self):
        from evolution.tiny_brain import TinyBrain, build_vocab, encode, tokenize
        seqs = [tokenize("the cat sat on the mat"),
                tokenize("the cat sat on the floor"),
                tokenize("the dog sat on the mat")]
        vocab = build_vocab(seqs, 50)
        index = {t: i for i, t in enumerate(vocab)}
        brain = TinyBrain(vocab, {"context": 3, "hidden": 12, "embed": 4, "lr": 0.15, "seed": 7})
        ids = [encode(s, index) for s in seqs]
        before = brain.evaluate(ids)
        brain.train([(s, 1.0) for s in ids], 60)
        after = brain.evaluate(ids)
        self.assertGreater(after, before)

    def test_brain_export_roundtrip(self):
        from evolution.tiny_brain import TinyBrain, build_vocab, tokenize
        seqs = [tokenize("def add(a, b): return a + b")]
        vocab = build_vocab(seqs, 50)
        brain = TinyBrain(vocab, {"context": 3, "hidden": 8, "embed": 4, "lr": 0.1, "seed": 3})
        clone = TinyBrain.from_dict(brain.to_dict())
        self.assertEqual([t for t, _ in brain.predict_top("def add(a,")], [t for t, _ in clone.predict_top("def add(a,")])

    def test_symbol_market_creates_brain_champion(self):
        cfg = load_config()
        cfg["initial_population"] = 8
        cfg["carrying_capacity"] = 30
        cfg["grid_size"] = 16
        cfg["brain_steps_scale"] = 0.08
        world = World(cfg, seed=21)
        org = world.organisms[0]
        org["genome"] = smart_genome(learning=0.55, memory=0.58, planning=0.79,
                                     abstraction=0.57, language=0.3, code=0.6, tool_use=0.58)
        org["energy"] = 150.0
        result = world._symbol_market()
        self.assertGreaterEqual(result["brain_trained"], 1)
        self.assertIsNotNone(world.brain_graph_champion)
        self.assertIn("vocab_size", world.brain_graph_champion)
        self.assertIn("graph", world.brain_graph_champion)


class ArchSearchTests(unittest.TestCase):
    def _toy(self):
        from evolution.tiny_brain import build_vocab, encode, tokenize
        seqs = [tokenize("the cat sat on the mat and the dog sat on the floor"),
                tokenize("the cat sat on the mat and the bird sat on the tree")]
        vocab = build_vocab(seqs, 60)
        idx = {t: i for i, t in enumerate(vocab)}
        return vocab, [encode(s, idx) for s in seqs]

    def test_every_mixer_learns(self):
        from evolution.arch_brain import MIXERS, ArchBrain
        vocab, ids = self._toy()
        for mixer in MIXERS:
            arch = {"mixer": mixer, "layers": 1, "context": 4, "hidden": 16,
                    "embed": 6, "decay": 0.7, "lr": 0.08, "seed": 5}
            brain = ArchBrain(vocab, arch)
            before = brain.evaluate(ids, max_positions=200)
            brain.train([(s, 1.0) for s in ids], 120)
            after = brain.evaluate(ids, max_positions=200)
            self.assertGreater(after, before, mixer)

    def test_arch_mutation_bounds(self):
        from evolution.arch_brain import MIXERS, crossover_arch, mutate_arch, random_arch
        rng = random.Random(9)
        a = mutate_arch(random_arch(rng), rng)
        self.assertIn(a["mixer"], MIXERS)
        self.assertTrue(1 <= a["context"] <= 8)
        self.assertTrue(4 <= a["hidden"] <= 64)
        child = crossover_arch(a, random_arch(rng), rng)
        self.assertEqual(set(child), set(a))

    def test_short_search_finds_something(self):
        from evolution.arch_search import run_search
        result = run_search(population=6, generations=2, steps=25, seed=3, eval_positions=120)
        self.assertEqual(len(result["history"]), 2)
        self.assertIn(result["best_arch"]["mixer"],
                      ["window", "pool", "decay", "gated", "conv"])
        self.assertIn("baseline_accuracy", result["history"][0])


class EvoBrainTests(unittest.TestCase):
    def test_proto_graph_evaluates_and_mutations_stay_valid(self):
        from evolution.evo_brain import (evaluate_graph, make_proto_graph,
                                         mutate_graph, prepare_symbol_data, validate_graph)
        vocab, ev, _va = prepare_symbol_data(vocab_cap=48, chunks_per_stream=1)
        rng = random.Random(4)
        g = make_proto_graph(rng, len(vocab))
        self.assertTrue(validate_graph(g, len(vocab)))
        acc, _ops = evaluate_graph(g, ev, len(vocab))
        self.assertTrue(0.0 <= acc <= 1.0)
        for _ in range(30):
            g2 = mutate_graph(g, rng, len(vocab))
            self.assertTrue(validate_graph(g2, len(vocab)))

    def test_graft_brain_stays_valid(self):
        from evolution.evo_brain import (graft_brain, make_proto_graph,
                                         prepare_symbol_data, validate_graph)
        vocab, _ev, _va = prepare_symbol_data(vocab_cap=48, chunks_per_stream=1)
        rng = random.Random(5)
        donor = make_proto_graph(rng, len(vocab), n_nodes=3)
        recip = make_proto_graph(rng, len(vocab), n_nodes=1)
        for _ in range(20):
            out = graft_brain(recip, donor, rng, len(vocab))
            self.assertTrue(validate_graph(out, len(vocab)))

    def test_short_pure_evolution_runs(self):
        from evolution.evo_brain import run_evolution, validate_graph
        result = run_evolution(generations=3, population_size=12, seed=6,
                               vocab_cap=48, chunks_per_stream=1)
        self.assertEqual(len(result["history"]), 3)
        self.assertTrue(validate_graph(result["best_graph"], len(result["vocab"])))
        self.assertGreaterEqual(result["history"][-1]["mean_accuracy"],
                                result["history"][0]["mean_accuracy"] - 0.02)

if __name__ == "__main__":
    unittest.main()
