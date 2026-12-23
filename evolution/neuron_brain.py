"""Evolved neuron graphs — brains that evolution itself designs.

Each creature carries a tiny graph of neurons wired from its senses to
four modulator outputs (perception / learning / planning / sociality
scaling). Nothing here is trained: the graph is only ever evaluated
forward. Neuron *kinds* (linear, relu, tanh, step, leaky/integrating,
oscillatory), wiring, weights and biases are all heritable traits —
inherited with mutations at reproduction, and grown/pruned within a
lifetime by experience (growth and pruning are priced in energy by the
engine). Evolution discovers which neuron types suit each lineage's
niche; this module only supplies the toolkit, the way biology supplies
proteins. An empty graph is exactly neutral (all outputs 0).

Graph format (JSON-safe):
    {"nodes": [{"id": int, "act": kind, "bias": float}, ...],
     "edges": [[src_kind, src_id, dst_kind, dst_id, weight], ...],
     "next_id": int}
src_kind: "sense" (0..5) | "node" (same-iteration) | "prev" (last iteration)
dst_kind: "node" | "out" (0..3)
"""
import copy
import math
import random
from typing import Dict, List, Optional, Set, Tuple

ACTS = ["linear", "relu", "tanh", "step", "leaky", "osc"]
N_SENSES = 6
N_OUT = 4
MAX_NODES = 16
MAX_EDGES = 80
ITERATIONS = 4


def proto_graph() -> Dict:
    """Empty (neutral) graph: evolution has built nothing yet."""
    return {"nodes": [], "edges": [], "next_id": 0}


def validate_graph(g) -> bool:
    if not isinstance(g, dict):
        return False
    nodes = g.get("nodes", [])
    edges = g.get("edges", [])
    if len(nodes) > MAX_NODES or len(edges) > MAX_EDGES:
        return False
    ids = set()
    for n in nodes:
        if n.get("id") in ids or n.get("act") not in ACTS:
            return False
        ids.add(n["id"])
        if not isinstance(n.get("bias", 0.0), (int, float)):
            return False
    for e in edges:
        if len(e) != 5:
            return False
        sk, si, dk, di, w = e
        if sk == "sense" and not (0 <= si < N_SENSES):
            return False
        if sk in ("node", "prev") and si not in ids:
            return False
        if sk not in ("sense", "node", "prev"):
            return False
        if dk == "node" and di not in ids:
            return False
        if dk == "out" and not (0 <= di < N_OUT):
            return False
        if dk not in ("node", "out") or not isinstance(w, (int, float)):
            return False
    return True


def _act(kind: str, x: float, prev_self: float, it: int) -> float:
    if kind == "relu":
        v = x if x > 0 else 0.0
    elif kind == "tanh":
        v = math.tanh(x)
    elif kind == "step":
        v = 1.0 if x > 0 else 0.0
    elif kind == "leaky":  # integrates over iterations (temporal smoothing)
        v = 0.8 * prev_self + 0.2 * x
    elif kind == "osc":  # oscillatory dynamics, phase advances per iteration
        v = math.sin(x + 1.7 * it)
    else:  # linear
        v = x
    return max(-8.0, min(8.0, v))


def evaluate_neural_graph(graph: Optional[Dict], senses: List[float]) -> Tuple[List[float], Set[int]]:
    """Forward-only evaluation. Returns (outputs[4], fired_node_ids)."""
    if not graph or not graph.get("nodes"):
        return [0.0] * N_OUT, set()
    nodes = sorted(graph["nodes"], key=lambda n: n["id"])
    by_dst: Dict[Tuple[str, int], List] = {}
    for e in graph["edges"]:
        by_dst.setdefault((e[2], e[3]), []).append(e)

    def src_val(sk, si, cur, prev):
        if sk == "sense":
            return senses[si] if 0 <= si < len(senses) else 0.0
        if sk == "prev":
            return prev.get(si, 0.0)
        return cur.get(si, 0.0)

    prev = {n["id"]: 0.0 for n in nodes}
    cur = dict(prev)
    outs = [0.0] * N_OUT
    for it in range(ITERATIONS):
        cur = {}
        for n in nodes:
            s = float(n.get("bias", 0.0))
            for (sk, si, dk, di, w) in by_dst.get(("node", n["id"]), ()):
                s += w * src_val(sk, si, cur, prev)
            cur[n["id"]] = _act(n.get("act", "linear"), s, prev.get(n["id"], 0.0), it)
        outs = [0.0] * N_OUT
        for oi in range(N_OUT):
            tot = 0.0
            for (sk, si, dk, di, w) in by_dst.get(("out", oi), ()):
                tot += w * src_val(sk, si, cur, prev)
            outs[oi] = tot
        prev = cur
    fired = {nid for nid, v in cur.items() if abs(v) > 0.05}
    return outs, fired


def _copy(g: Dict) -> Dict:
    return copy.deepcopy(g)


def _rand_src(g: Dict, rng: random.Random):
    kinds = ["sense"] + (["node", "prev"] if g["nodes"] else [])
    sk = rng.choice(kinds)
    if sk == "sense":
        return (sk, rng.randrange(N_SENSES))
    return (sk, rng.choice(g["nodes"])["id"])


def _add_node(g: Dict, rng: random.Random, act: Optional[str] = None) -> int:
    nid = g.get("next_id", 0)
    g["next_id"] = nid + 1
    g["nodes"].append({"id": nid, "act": act or rng.choice(ACTS),
                       "bias": round(rng.gauss(0.0, 0.2), 3)})
    return nid


def _add_edge(g: Dict, rng: random.Random) -> bool:
    if len(g["edges"]) >= MAX_EDGES:
        return False
    dsts = [("node", n["id"]) for n in g["nodes"]] + [("out", i) for i in range(N_OUT)]
    if not dsts:
        return False
    sk, si = _rand_src(g, rng)
    dk, di = rng.choice(dsts)
    if (dk, di) == (sk, si) and sk == "node":
        return False
    g["edges"].append([sk, si, dk, di, round(rng.gauss(0.0, 0.7), 3)])
    return True


def _remove_node(g: Dict, nid: int) -> None:
    g["nodes"] = [n for n in g["nodes"] if n["id"] != nid]
    g["edges"] = [e for e in g["edges"]
                  if not ((e[2] == "node" and e[3] == nid)
                          or (e[0] in ("node", "prev") and e[1] == nid))]


def mutate_graph(g: Optional[Dict], rng: random.Random) -> Dict:
    """One inheritance step: parent graph + a few structural mutations.
    Falls back to an unchanged copy if anything would become invalid."""
    src = _copy(g) if g else proto_graph()
    out = _copy(src)
    try:
        for _ in range(rng.randint(1, 3)):
            op = rng.random()
            if op < 0.30 and out["edges"]:
                e = rng.choice(out["edges"])
                e[4] = round(e[4] + rng.gauss(0.0, 0.35), 3)
            elif op < 0.55:
                _add_edge(out, rng)
            elif op < 0.70 and len(out["nodes"]) < MAX_NODES:
                nid = _add_node(out, rng)
                _add_edge(out, rng)
                _sk, _si = _rand_src(out, rng)
                out["edges"].append([_sk, _si, "out", rng.randrange(N_OUT), round(rng.gauss(0.0, 0.7), 3)])
            elif op < 0.85 and out["nodes"]:
                n = rng.choice(out["nodes"])
                n["act"] = rng.choice(ACTS)
            elif out["nodes"]:
                _remove_node(out, rng.choice(out["nodes"])["id"])
        if len(out["nodes"]) > MAX_NODES:
            out["nodes"] = out["nodes"][:MAX_NODES]
            keep = {n["id"] for n in out["nodes"]}
            out["edges"] = [e for e in out["edges"]
                            if (e[2] != "node" or e[3] in keep) and (e[0] not in ("node", "prev") or e[1] in keep)]
    except Exception:
        return src
    return out if validate_graph(out) else src


def grow_graph(g: Optional[Dict], fired: Set[int], rng: random.Random) -> Dict:
    """Within-lifetime growth (called after learning wins): duplicate a
    neuron that fired, or add a new neuron kind wired into the graph."""
    src = _copy(g) if g else proto_graph()
    out = _copy(src)
    try:
        if not out["nodes"]:
            nid = _add_node(out, rng, act=rng.choice(["step", "leaky", "osc", "relu", "tanh"]))
            out["edges"].append(["sense", rng.randrange(N_SENSES), "node", nid,
                                 round(rng.uniform(0.4, 1.2), 3)])
            out["edges"].append(["node", nid, "out", rng.randrange(N_OUT),
                                 round(rng.choice([-1, 1]) * rng.uniform(0.4, 1.2), 3)])
        elif rng.random() < 0.55 and (fired & {n["id"] for n in out["nodes"]}) \
                and len(out["nodes"]) < MAX_NODES:
            base = next(n for n in out["nodes"] if n["id"] in fired)
            nid = _add_node(out, rng, act=base["act"])
            out["nodes"][-1]["bias"] = round(base.get("bias", 0.0) + rng.gauss(0.0, 0.15), 3)
            for e in list(out["edges"]):
                if e[2] == "node" and e[3] == base["id"]:
                    out["edges"].append([e[0], e[1], "node", nid, round(e[4] * rng.uniform(0.7, 1.3), 3)])
                if e[0] == "node" and e[1] == base["id"] and rng.random() < 0.5:
                    out["edges"].append(["node", nid, e[2], e[3], round(rng.gauss(0.0, 0.7), 3)])
        else:
            if len(out["nodes"]) < MAX_NODES and rng.random() < 0.6:
                _add_node(out, rng)
            _add_edge(out, rng)
    except Exception:
        return src
    return out if validate_graph(out) else src


def prune_graph(g: Dict, fired: Set[int], rng: random.Random) -> Dict:
    """Within-lifetime pruning (called after winless seasons): remove a
    neuron that stayed silent, else a random one."""
    out = _copy(g)
    if not out.get("nodes"):
        return out
    silent = [n["id"] for n in out["nodes"] if n["id"] not in fired]
    victim = rng.choice(silent) if silent else rng.choice(out["nodes"])["id"]
    _remove_node(out, victim)
    return out if validate_graph(out) else _copy(g)
