"""Pure-evolution brains: architecture emerges, nothing is gradient-trained.

A brain is a small graph, not a transformer and not a fixed MLP:

  * **input taps** — which past symbols (t-1, t-2, …) the graph may see,
  * **hidden nodes** — each with an activation (tanh/relu/sigmoid/linear),
  * **edges** — weighted connections from inputs, earlier nodes, or a node's
    own *previous-timestep* value (recurrence), to nodes or output tokens,
  * **output nodes** — one score per vocabulary token.

A genome-less "proto-brain" starts with 0–3 hidden nodes and sparse random
edges (gen-0 ≈ a random bigram scorer).  There is **no backpropagation and
no training loop anywhere in this module**: weights and wiring change only
by mutation (add/remove node, add/delete/perturb edge, add input tap,
duplicate node, change activation) and selection over generations, scored by
forward-pass accuracy on symbol-stream chunks minus a compute penalty.
This mirrors the organism evolution: structure accumulates the way organs do.
"""
from __future__ import annotations
import copy
import math
import random
from typing import Dict, List, Sequence, Tuple

from .tiny_brain import build_vocab, load_streams, tokenize

ACTIVATIONS = ["tanh", "relu", "sigmoid", "linear"]
MAX_NODES, MAX_EDGES = 48, 260


# --------------------------------------------------------------------- data
def prepare_symbol_data(vocab_cap: int = 96, seed: int = 999, corpus_dir: str = None,
                        chunk_len: int = 24, chunks_per_stream: int = 4):
    """Deterministic symbol-stream chunks (the 'environment' puzzles).

    Returns (vocab, eval_chunks, val_chunks): eval chunks are drawn from the
    first 85% of each stream (in-world experience), val chunks from the held
    out tail (generalisation check).  Chunk = token-id list; the graph
    predicts each next token from earlier tokens in the chunk.
    """
    files = load_streams(corpus_dir)
    all_tokens = list(files.values())
    vocab = build_vocab(all_tokens, vocab_cap)
    index = {t: i for i, t in enumerate(vocab)}
    rng = random.Random(seed)

    def chunks_from(ids, count):
        out = []
        if len(ids) <= chunk_len:
            return out
        starts = [rng.randrange(0, len(ids) - chunk_len) for _ in range(count)]
        return [ids[s:s + chunk_len] for s in starts]

    eval_chunks, val_chunks = [], []
    for toks in files.values():
        ids = [index.get(t, 1) for t in toks]
        cut = max(1, int(len(ids) * 0.85))
        eval_chunks += chunks_from(ids[:cut], chunks_per_stream)
        val_chunks += chunks_from(ids[cut:], max(1, chunks_per_stream // 2))
    return vocab, eval_chunks, val_chunks


# --------------------------------------------------------------------- graph
def _rand_edge(rng, dst_nodes, taps, vocab_size, new_node_id=None):
    """Random edge into a random node/output. src constrained so the graph
    stays evaluable: node sources must be earlier (same-step) or any node
    via 'prev' (previous timestep, includes self-recurrence)."""
    dst_is_node = bool(dst_nodes) and rng.random() < 0.45
    if dst_is_node:
        dst_id = rng.choice(dst_nodes)
        dst = ["node", dst_id]
        src_choices = ["in", "prev"] + (["node"] if dst_id > 0 else [])
        # node-source ids must be < dst_id
        node_srcs = list(range(dst_id))
    else:
        dst = ["out", rng.randrange(2, vocab_size)]
        src_choices = ["in", "prev", "node"]
        node_srcs = list(dst_nodes)
    kind = rng.choice(src_choices)
    if kind == "in":
        src = ["in", rng.choice(taps), rng.randrange(2, vocab_size)]
    elif kind == "prev":
        if not dst_nodes:
            src = ["in", rng.choice(taps), rng.randrange(2, vocab_size)]
        else:
            src = ["prev", rng.choice(dst_nodes)]
    else:
        if not node_srcs:
            src = ["in", rng.choice(taps), rng.randrange(2, vocab_size)]
        else:
            src = ["node", rng.choice(node_srcs)]
    return {"src": src, "dst": dst, "w": round(rng.gauss(0.0, 0.6), 4)}


def make_proto_graph(rng: random.Random, vocab_size: int, n_nodes: int = None) -> Dict:
    """Gen-0 brain: 0–3 hidden nodes, sparse random edges (≈ random bigram)."""
    if n_nodes is None:
        n_nodes = rng.randint(0, 3)
    nodes = [{"id": i, "act": rng.choice(ACTIVATIONS), "bias": round(rng.gauss(0, 0.1), 4)}
             for i in range(n_nodes)]
    edges = []
    # one weak random input edge per output token so logits are not all zero
    for tok in range(2, vocab_size):
        edges.append({"src": ["in", 1, rng.randrange(2, vocab_size)],
                      "dst": ["out", tok], "w": round(rng.gauss(0, 0.35), 4)})
    for node in nodes:
        for _ in range(rng.randint(1, 3)):
            edges.append(_rand_edge(rng, [n["id"] for n in nodes], [1], vocab_size))
    return {"taps": [1], "nodes": nodes, "edges": edges, "next_id": n_nodes}


def validate_graph(graph: Dict, vocab_size: int) -> bool:
    ids = {n["id"] for n in graph["nodes"]}
    for e in graph["edges"]:
        s, d = e["src"], e["dst"]
        if s[0] == "in" and s[1] not in graph["taps"]:
            return False
        if s[0] == "node" and (s[1] not in ids or (d[0] == "node" and s[1] >= d[1])):
            return False
        if s[0] == "prev" and s[1] not in ids:
            return False
        if d[0] == "node" and d[1] not in ids:
            return False
    return True


def graph_params(graph: Dict) -> int:
    return len(graph["edges"]) + len(graph["nodes"])


def _activate(kind: str, x: float) -> float:
    if kind == "tanh":
        v = math.tanh(x)
    elif kind == "relu":
        v = x if x > 0 else 0.0
    elif kind == "sigmoid":
        v = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))
    else:
        v = x
    return max(-12.0, min(12.0, v))


def evaluate_graph(graph: Dict, chunks: Sequence[Sequence[int]], vocab_size: int) -> Tuple[float, int]:
    """Forward-only scoring: next-token accuracy + total edge ops executed."""
    nodes = sorted(graph["nodes"], key=lambda n: n["id"])
    by_dst: Dict[tuple, list] = {}
    for e in graph["edges"]:
        by_dst.setdefault(tuple(e["dst"]), []).append(e)
    correct = total = ops = 0
    for chunk in chunks:
        prev_vals: Dict[int, float] = {}
        history: List[int] = []
        for pos in range(len(chunk)):
            cur: Dict[int, float] = {}

            def src_value(src):
                if src[0] == "in":
                    idx = pos - src[1]
                    return 1.0 if idx >= 0 and history[idx] == src[2] else 0.0
                if src[0] == "node":
                    return cur.get(src[1], 0.0)
                return prev_vals.get(src[1], 0.0)

            for node in nodes:
                s = node["bias"]
                for e in by_dst.get(("node", node["id"]), ()):  # type: ignore[arg-type]
                    s += e["w"] * src_value(e["src"])
                    ops += 1
                cur[node["id"]] = _activate(node["act"], s)
            logits = [0.0] * vocab_size
            # accumulate outputs (iterate edges once more via by_dst on outs)
            for (kind, tok), es in by_dst.items():
                if kind != "out":
                    continue
                s = 0.0
                for e in es:
                    s += e["w"] * src_value(e["src"])
                    ops += 1
                logits[tok] = s
            target = chunk[pos]
            if target >= 2:
                pred = max(range(2, vocab_size), key=lambda i: logits[i])
                total += 1
                if pred == target:
                    correct += 1
            prev_vals = cur
            history.append(chunk[pos])
    return (correct / max(1, total)), ops


def fitness_of(graph: Dict, chunks, vocab_size: int) -> Dict:
    acc, ops = evaluate_graph(graph, chunks, vocab_size)
    params = graph_params(graph)
    penalty = 0.03 * max(0.0, math.log10(max(1, params)) - 2.0) + ops * 1e-7
    return {"accuracy": round(acc, 4), "ops": int(ops), "params": params,
            "fitness": round(acc - penalty, 4)}


# ------------------------------------------------------------------ mutation
def mutate_graph(graph: Dict, rng: random.Random, vocab_size: int, max_ops: int = 3) -> Dict:
    g = copy.deepcopy(graph)
    nodes = g["nodes"]
    node_ids = [n["id"] for n in nodes]
    for _ in range(rng.randint(1, max_ops)):
        op = rng.choices(
            ["perturb", "add_edge", "del_edge", "add_node", "del_node",
             "change_act", "add_tap", "del_tap", "duplicate"],
            weights=[3, 3, 1.5, 2, 0.7, 0.8, 1.2, 0.4, 0.8], k=1)[0]
        if op == "perturb" and g["edges"]:
            for e in rng.sample(g["edges"], min(len(g["edges"]), rng.randint(1, 3))):
                e["w"] = round(max(-4.0, min(4.0, e["w"] + rng.gauss(0, 0.18))), 4)
        elif op == "add_edge" and len(g["edges"]) < MAX_EDGES:
            targets = node_ids if node_ids else []
            g["edges"].append(_rand_edge(rng, targets, g["taps"], vocab_size))
        elif op == "del_edge" and len(g["edges"]) > vocab_size // 2:
            g["edges"].pop(rng.randrange(len(g["edges"])))
        elif op == "add_node" and len(nodes) < MAX_NODES:
            nid = g["next_id"]
            g["next_id"] += 1
            nodes.append({"id": nid, "act": rng.choice(ACTIVATIONS),
                          "bias": round(rng.gauss(0, 0.1), 4)})
            for _ in range(rng.randint(1, 3)):
                src_kind = rng.choice(["in", "prev"] + (["node"] if node_ids else []))
                if src_kind == "in":
                    src = ["in", rng.choice(g["taps"]), rng.randrange(2, vocab_size)]
                elif src_kind == "prev" and node_ids:
                    src = ["prev", rng.choice(node_ids)]
                elif src_kind == "node" and node_ids:
                    src = ["node", rng.choice(node_ids)]
                else:
                    src = ["in", rng.choice(g["taps"]), rng.randrange(2, vocab_size)]
                g["edges"].append({"src": src, "dst": ["node", nid], "w": round(rng.gauss(0, 0.6), 4)})
            node_ids.append(nid)
        elif op == "del_node" and len(nodes) > 1:
            victim = rng.choice(node_ids)
            nodes[:] = [n for n in nodes if n["id"] != victim]
            g["edges"] = [e for e in g["edges"]
                          if e["dst"] != ["node", victim]
                          and e["src"] not in (["node", victim], ["prev", victim])]
            node_ids.remove(victim)
        elif op == "change_act" and nodes:
            rng.choice(nodes)["act"] = rng.choice(ACTIVATIONS)
        elif op == "add_tap":
            choices = [t for t in range(2, 7) if t not in g["taps"]]
            if choices:
                g["taps"] = sorted(g["taps"] + [rng.choice(choices)])
        elif op == "del_tap" and len(g["taps"]) > 1:
            tap = rng.choice([t for t in g["taps"] if t > 1])
            g["taps"] = [t for t in g["taps"] if t != tap]
            g["edges"] = [e for e in g["edges"] if not (e["src"][0] == "in" and e["src"][1] == tap)]
        elif op == "duplicate" and nodes and len(nodes) < MAX_NODES:
            src_node = rng.choice(nodes)
            nid = g["next_id"]
            g["next_id"] += 1
            nodes.append({"id": nid, "act": src_node["act"],
                          "bias": round(src_node["bias"] + rng.gauss(0, 0.05), 4)})
            for e in g["edges"]:
                if e["dst"] == ["node", src_node["id"]]:
                    g["edges"].append({"src": copy.deepcopy(e["src"]), "dst": ["node", nid],
                                       "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
            node_ids.append(nid)
    if not validate_graph(g, vocab_size):  # mutations must never break evaluability
        return copy.deepcopy(graph)
    return g


def inherit_graph(parent: Dict, rng: random.Random, vocab_size: int) -> Dict:
    """Child brain: parent's wiring with a small number of structural mutations."""
    return mutate_graph(parent, rng, vocab_size, max_ops=2)


def crossover_graph(a: Dict, b: Dict, rng: random.Random) -> Dict:
    """Edge-set crossover: union of both parents' edges sampled, taps merged."""
    child = copy.deepcopy(a)
    child["taps"] = sorted(set(a["taps"]) | set(b["taps"]))[:4]
    pool = []
    seen = set()
    for e in a["edges"] + b["edges"]:
        key = (tuple(e["src"]), tuple(e["dst"]))
        if key not in seen:
            seen.add(key)
            pool.append(copy.deepcopy(e))
    rng.shuffle(pool)
    child["edges"] = pool[:min(MAX_EDGES, len(pool))]
    # keep nodes referenced by edges (x-over of node sets can orphan edges)
    referenced = {e["dst"][1] for e in child["edges"] if e["dst"][0] == "node"}
    referenced |= {e["src"][1] for e in child["edges"] if e["src"][0] in ("node", "prev")}
    nodes_by_id = {n["id"]: n for n in a["nodes"] + b["nodes"]}
    child["nodes"] = [nodes_by_id[i] for i in sorted(referenced) if i in nodes_by_id][:MAX_NODES]
    child["next_id"] = max([n["id"] for n in child["nodes"]], default=-1) + 1
    if len(child["nodes"]) > MAX_NODES:
        child["nodes"] = child["nodes"][:MAX_NODES]
    if not validate_graph(child, 10 ** 9):
        return copy.deepcopy(a)
    return child


# ------------------------------------------------------------------ evolution
def run_evolution(generations: int = 50, population_size: int = 72, seed: int = 1,
                  vocab_cap: int = 96, corpus_dir: str = None,
                  chunk_len: int = 24, chunks_per_stream: int = 3,
                  elite_frac: float = 0.12) -> Dict:
    """Evolve proto-brains by selection only. No gradient training anywhere."""
    rng = random.Random(seed)
    vocab, eval_chunks, val_chunks = prepare_symbol_data(
        vocab_cap=vocab_cap, seed=999, corpus_dir=corpus_dir,
        chunk_len=chunk_len, chunks_per_stream=chunks_per_stream)
    V = len(vocab)
    pop = [make_proto_graph(rng, V) for _ in range(population_size)]

    def tournament(scored):
        cands = [rng.choice(scored) for _ in range(min(4, len(scored)))]
        return max(cands, key=lambda t: t[0]["fitness"])[1]

    history, best_graph, best_metrics = [], None, None
    for gen in range(generations):
        scored = [(fitness_of(g, eval_chunks, V), g) for g in pop]
        scored.sort(key=lambda t: -t[0]["fitness"])
        best_metrics, best_graph = scored[0]
        history.append({
            "gen": gen + 1, "best_accuracy": best_metrics["accuracy"],
            "best_fitness": best_metrics["fitness"], "best_params": best_metrics["params"],
            "best_nodes": len(best_graph["nodes"]), "best_taps": list(best_graph["taps"]),
            "mean_accuracy": round(sum(m["accuracy"] for m, _ in scored) / len(scored), 4),
        })
        n_elite = max(2, int(population_size * elite_frac))
        new_pop = [copy.deepcopy(g) for _, g in scored[:n_elite]]
        while len(new_pop) < population_size:
            if rng.random() < 0.35:
                child = crossover_graph(tournament(scored), tournament(scored), rng)
                child = mutate_graph(child, rng, V, max_ops=2)
            else:
                child = mutate_graph(tournament(scored), rng, V, max_ops=3)
            new_pop.append(child)
        pop = new_pop
    scored = [(fitness_of(g, eval_chunks, V), g) for g in pop]
    scored.sort(key=lambda t: -t[0]["fitness"])
    if best_metrics is None or scored[0][0]["fitness"] > best_metrics["fitness"]:
        best_metrics, best_graph = scored[0]
    val_acc, _ = evaluate_graph(best_graph, val_chunks, V)
    return {"best_graph": best_graph, "best_metrics": best_metrics,
            "val_accuracy": round(val_acc, 4), "history": history,
            "vocab": vocab, "eval_chunks": eval_chunks, "val_chunks": val_chunks}


def graft_brain(recipient: Dict, donor: Dict, rng: random.Random, vocab_size: int) -> Dict:
    """Social horizontal transfer: copy a fragment of a neighbour's wiring.

    Two modes: (a) copy a few donor edges that target outputs (adding their
    input taps to the recipient if needed), or (b) transplant one whole donor
    node — new id in the recipient — with its inbound edges remapped and its
    outbound-to-output edges rewired to the new node.  Returns a validated
    new graph (or a copy of the recipient if the graft would break it).
    """
    g = copy.deepcopy(recipient)
    if rng.random() < 0.5 and donor["nodes"]:
        # --- transplant one node
        if len(g["nodes"]) >= MAX_NODES:
            return g
        src_node = rng.choice(donor["nodes"])
        nid = g["next_id"]
        g["next_id"] += 1
        g["nodes"].append({"id": nid, "act": src_node["act"],
                           "bias": round(src_node["bias"] + rng.gauss(0, 0.05), 4)})
        recip_ids = {n["id"] for n in recipient["nodes"]}
        for e in donor["edges"]:
            if e["dst"] == ["node", src_node["id"]]:
                src = e["src"]
                if src[0] == "in":
                    if src[1] not in g["taps"]:
                        g["taps"] = sorted(g["taps"] + [src[1]])
                    g["edges"].append({"src": list(src), "dst": ["node", nid],
                                       "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
                elif src[0] == "prev" and src[1] in recip_ids:
                    g["edges"].append({"src": list(src), "dst": ["node", nid],
                                       "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
                elif src[0] == "prev" and src[1] == src_node["id"]:
                    g["edges"].append({"src": ["prev", nid], "dst": ["node", nid],
                                       "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
                elif src[0] == "node" and src[1] in recip_ids and src[1] < nid:
                    g["edges"].append({"src": list(src), "dst": ["node", nid],
                                       "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
            elif e["src"] == ["node", src_node["id"]] and e["dst"][0] == "out":
                g["edges"].append({"src": ["node", nid], "dst": list(e["dst"]),
                                   "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
    else:
        # --- copy a few output-targeted edges
        cands = [e for e in donor["edges"] if e["dst"][0] == "out"
                 and (e["src"][0] == "in"
                      or (e["src"][0] in ("node", "prev")
                          and e["src"][1] in {n["id"] for n in recipient["nodes"]}))]
        if not cands:
            return g
        for e in rng.sample(cands, min(len(cands), rng.randint(1, 4))):
            if e["src"][0] == "in" and e["src"][1] not in g["taps"]:
                g["taps"] = sorted(g["taps"] + [e["src"][1]])
            if len(g["edges"]) < MAX_EDGES:
                g["edges"].append({"src": list(e["src"]), "dst": list(e["dst"]),
                                   "w": round(e["w"] + rng.gauss(0, 0.08), 4)})
    return g if validate_graph(g, vocab_size) else copy.deepcopy(recipient)
