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



class GuardrailTests(unittest.TestCase):
    def test_fresh_verification_passes_correct_programs(self):
        from evolution.code_solver import verify_fresh
        ok, frac, ev = verify_fresh(("sum_list", ("xs",)), "sum_list", random.Random(11))
        self.assertTrue(ok)
        self.assertEqual(frac, 1.0)
        self.assertEqual(ev, 24)  # two independent batches of 12
        ok2, _, _ = verify_fresh(("count_even", ("xs",)), "count_even", random.Random(12))
        self.assertTrue(ok2)

    def test_fresh_verification_rejects_wrong_programs(self):
        from evolution.code_solver import verify_fresh
        ok, frac, _ = verify_fresh(("len_xs",), "sum_list", random.Random(13))
        self.assertFalse(ok)
        self.assertLess(frac, 1.0)

    def test_fresh_batches_are_new_each_seed(self):
        from evolution.code_solver import fresh_inputs
        a = fresh_inputs(random.Random(21))
        b = fresh_inputs(random.Random(22))
        self.assertNotEqual(a, b)
        self.assertIn([], a)  # semantic edge case always present

    def test_code_attempt_must_pass_fresh_tests(self):
        from evolution.code_solver import attempt_code_task
        genome = {k: 0.9 for k in G.GENES}
        result = attempt_code_task(genome, "sum_list", random.Random(31))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["fresh_score"], 1.0)
        self.assertGreaterEqual(result["evaluations"], 24)  # verification billed too

    def test_maze_sizes_vary(self):
        from evolution.tasks import make_maze
        rng = random.Random(41)
        sizes = {make_maze(rng)["size"] for _ in range(40)}
        self.assertGreaterEqual(len(sizes), 3)

    def test_sequence_shapes_vary(self):
        from evolution.tasks import make_sequence_task
        rng = random.Random(51)
        tasks = [make_sequence_task(rng, 0.5) for _ in range(40)]
        self.assertGreaterEqual(len({len(t["shown"]) for t in tasks}), 2)
        for t in tasks:
            self.assertEqual(len(t["answer"]), 3)

    def test_arithmetic_ranges_widen_with_difficulty(self):
        from evolution.tasks import make_arithmetic_task
        lo = make_arithmetic_task(random.Random(61), 0.1)
        self.assertLessEqual(max(lo["a"], lo["b"], lo["c"]), 9)
        rng = random.Random(62)
        hi_max = 0
        for _ in range(300):
            t = make_arithmetic_task(rng, 0.9)
            hi_max = max(hi_max, t["a"], t["b"], t["c"])
        self.assertGreater(hi_max, 19)

    def test_overfit_attempt_burns_energy_and_prunes(self):
        from unittest.mock import patch as _patch
        cfg = load_config()
        cfg["initial_population"] = 1
        cfg["grid_size"] = 16
        cfg["sequence_reward"] = cfg["arithmetic_reward"] = cfg["maze_reward"] = 0.0
        world = World(cfg, seed=71)
        org = world.organisms[0]
        org["genome"] = {k: 0.9 for k in G.GENES}
        org["energy"] = 200.0
        org["stats"] = {"food": 0, "rewards": 0.0, "spent": 0.0, "tasks_tried": 0,
                        "tasks_won": 0, "code_tried": 0, "code_ok": 0,
                        "code_rejected": 0, "code_overfit": 0, "social": 0}
        fake = {"ok": False, "level": 4, "evaluations": 10, "task": "sum_list",
                "code": "def solve(xs):\n    return sum(xs)\n", "visible_score": 1.0,
                "hidden_score": 1.0, "fresh_score": 0.5,
                "reason": "failed_fresh_heldout_tests"}
        before = org["energy"]
        with _patch("evolution.engine.attempt_code_task", return_value=fake):
            world._labour()
        self.assertEqual(org["stats"]["code_overfit"], 1)
        self.assertEqual(org["stats"]["code_rejected"], 1)
        self.assertEqual(world.champions, [])
        # net energy loss: search cost + overfit penalty, zero reward
        # (puzzle rewards are zeroed above, so only small puzzle costs apply)
        self.assertLess(org["energy"], before - 8.0)

    def test_fitness_prunes_overfit_lineages(self):
        cfg = load_config()
        cfg["initial_population"] = 1
        world = World(cfg, seed=72)
        org = world.organisms[0]
        org["energy"] = 150.0
        org["_energy_start"] = 150.0
        clean = dict(org["stats"])
        clean["code_ok"] = 0
        clean["code_overfit"] = 0
        org["stats"] = dict(clean)
        f_clean = world.fitness(org)
        org["stats"] = dict(clean)
        org["stats"]["code_overfit"] = 5
        f_over = world.fitness(org)
        self.assertLess(f_over, f_clean - 20.0)

    def test_organisms_report_activity(self):
        from evolution.report import build_dashboard_data
        cfg = load_config()
        cfg["initial_population"] = 40
        cfg["grid_size"] = 20
        world = World(cfg, seed=81)
        world.run_generations(4)
        allowed = {"foraging", "pattern", "arithmetic", "maze", "coding", "fleeing", "sharing", "resting"}
        acts = {o.get("activity") for o in world.organisms}
        self.assertTrue(acts <= allowed)
        self.assertTrue(all(acts))
        data = build_dashboard_data(world.to_state())
        self.assertTrue(all(o.get("activity") in allowed for o in data["organisms"]))

    def test_capture_and_stitch_frames(self):
        from evolution.report import capture_frame, stitch_frames
        cfg = load_config()
        cfg["initial_population"] = 20
        cfg["grid_size"] = 16
        world = World(cfg, seed=91)
        world.run_generations(3)
        frame = capture_frame(world)
        self.assertTrue(frame)
        for row in frame:
            self.assertEqual(len(row), 8)
            if row[0] < 0:  # predator row
                self.assertEqual(row[3], 8)
            else:
                self.assertIn(row[3], range(8))
                self.assertTrue(0 <= row[4] <= 6)
        out1 = {"frames": [[[1, 2, 3, 0, 1]]]}
        out2 = {"frames": [[[2, 4, 5, 4, 6], [1, 9, 9, 0, 0]]]}
        stitched = stitch_frames([out1, out2], 100, 48)
        self.assertEqual(stitched["start_generation"], 100)
        self.assertEqual(sorted(r[0] for r in stitched["frames"][0]), [1, 2])


class PredatorTests(unittest.TestCase):
    def test_predators_hunt_and_multiply(self):
        cfg = load_config()
        cfg["initial_population"] = 30
        cfg["grid_size"] = 24
        cfg["ticks_per_season"] = 6
        world = World(cfg, seed=101)
        self.assertTrue(world.predators)  # genesis seeds a few predators
        world.predators[0]["energy"] = 500.0
        world.predators[0]["x"] = world.organisms[0]["x"]
        world.predators[0]["y"] = world.organisms[0]["y"]
        world.config["predator_cap"] = 40
        before = len(world.predators)
        world.run_generations(3)
        self.assertGreaterEqual(len(world.predators), before)  # rich predators reproduce
        self.assertTrue(any(o["stats"].get("hurt_by_predator", 0) > 0
                            or o.get("activity") == "fleeing" for o in world.organisms))

    def test_fleeing_creature_warns_neighbour(self):
        cfg = load_config()
        cfg["initial_population"] = 2
        cfg["grid_size"] = 30
        cfg["ticks_per_season"] = 2
        world = World(cfg, seed=102)
        prey, neighbour = world.organisms[0], world.organisms[1]
        for o in (prey, neighbour):
            o["genome"] = {k: 0.5 for k in G.GENES}
            o["genome"]["perception"] = 0.95
            o["genome"]["sociality"] = 0.9
            o["energy"] = 150.0
        prey["x"], prey["y"] = 15, 15
        neighbour["x"], neighbour["y"] = 16, 15
        neighbour["memory"] = []
        world.predators = [world._new_predator(19, 15)]
        world._forage("plenty")
        self.assertGreater(world._act_counts.get(prey["id"], {}).get("fleeing", 0), 0)
        self.assertTrue(any(m[2] < 0 for m in neighbour["memory"]))

    def test_old_save_loads_without_losing_evolution(self):
        """Upgrade guarantee: new mechanics default into old saves
        additively and act only from the NEXT season — the evolved
        population, genomes, history and champions are never wiped."""
        cfg = load_config()
        cfg["initial_population"] = 25
        cfg["grid_size"] = 20
        world = World(cfg, seed=111)
        world.run_generations(3)
        state = world.to_state()
        for o in state["organisms"]:
            o.pop("activity", None)  # simulate a pre-feature save
        state.pop("predators", None)
        state.pop("pred_next_id", None)
        before = {o["id"]: (dict(o["genome"]), o["energy"]) for o in state["organisms"]}
        champs_before = [dict(c) for c in state.get("champions", [])]
        gen_before = state["generation"]
        hist_before = len(state.get("history", []))
        w2 = World.from_state(state, seed=112)
        self.assertEqual(w2.generation, gen_before)
        self.assertEqual(len(w2.organisms), len(before))
        self.assertEqual(w2.champions, champs_before)
        self.assertEqual(len(w2.history), hist_before)
        for o in w2.organisms:  # every evolved creature intact, exactly as saved
            g0, e0 = before[o["id"]]
            self.assertEqual(o["genome"], g0)
            self.assertEqual(o["energy"], e0)
        self.assertTrue(w2.predators)  # new stuff defaults in, additively
        w2.run_generations(1)  # ...and only acts from the next season
        self.assertEqual(w2.generation, gen_before + 1)
        self.assertTrue(w2.organisms)


class NeuronTests(unittest.TestCase):
    def test_neuron_pool_formulas(self):
        from evolution.engine import effective_genome, initial_neurons, neuron_factor
        self.assertEqual(initial_neurons({}), 4)
        smart = {k: 0.9 for k in G.GENES}
        self.assertGreater(initial_neurons(smart), initial_neurons({}))
        self.assertLess(neuron_factor(4), neuron_factor(64))
        self.assertLessEqual(neuron_factor(100000), 1.25)
        eff = effective_genome(smart, 64)
        self.assertEqual(eff["planning"], 1.0)  # boosted, clamped at gene bound
        self.assertEqual(eff["metabolism"], smart["metabolism"])  # untouched

    def test_neurons_change_over_lifetime(self):
        cfg = load_config()
        cfg["initial_population"] = 30
        cfg["grid_size"] = 20
        world = World(cfg, seed=121)
        start = {o["id"]: o.get("neurons", 0) for o in world.organisms}
        self.assertTrue(all(v >= 4 for v in start.values()))
        world.run_generations(6)
        changed = [o for o in world.organisms
                   if o["id"] in start and o.get("neurons") != start[o["id"]]]
        self.assertTrue(changed)  # growth and/or pruning actually happened


class NeuronBrainTests(unittest.TestCase):
    def test_empty_graph_is_neutral(self):
        from evolution.neuron_brain import evaluate_neural_graph, proto_graph
        outs, fired = evaluate_neural_graph(proto_graph(), [0.5] * 6)
        self.assertEqual(outs, [0.0] * 4)
        self.assertEqual(fired, set())

    def test_graph_ops_stay_valid(self):
        from evolution.neuron_brain import grow_graph, mutate_graph, prune_graph, proto_graph, validate_graph
        rng = random.Random(131)
        g = proto_graph()
        for _ in range(40):
            g = grow_graph(g, {0, 1, 2}, rng) if rng.random() < 0.6 else mutate_graph(g, rng)
            self.assertTrue(validate_graph(g))
            if g["nodes"]:
                g = prune_graph(g, set(), rng)
                self.assertTrue(validate_graph(g))

    def test_brains_grow_in_living_world(self):
        cfg = load_config()
        cfg["initial_population"] = 12
        cfg["grid_size"] = 20
        world = World(cfg, seed=132)
        for o in world.organisms:
            o["genome"] = {k: 0.85 for k in G.GENES}
            o["energy"] = 200.0
        world.run_generations(4)
        self.assertTrue(all("neural_graph" in o for o in world.organisms))
        self.assertTrue(any((o.get("neural_graph") or {}).get("nodes") for o in world.organisms))

if __name__ == "__main__":
    unittest.main()
