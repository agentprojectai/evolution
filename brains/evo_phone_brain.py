#!/usr/bin/env python3
"""Pure-evolution graph brain — phone runner (stdlib only, no training).

Copy evo_phone_brain.py and evo_brain.json into the same folder on your
phone, run this file, and type prompt fragments like:
    the cat sat on the | def add(a, b): return | for i in range(
The wiring in evo_brain.json evolved by mutation/selection only — this
runner just executes that graph forward, symbol by symbol, keeping its
recurrent (previous-timestep) state alive across your prompt.
"""
import json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
with open(os.path.join(HERE, "evo_brain.json")) as fh:
    D = json.load(fh)
VOCAB, GRAPH = D["vocab"], D["graph"]
INDEX = {t: i for i, t in enumerate(VOCAB)}
NODES = sorted(GRAPH["nodes"], key=lambda n: n["id"])
BY_DST = {}
for e in GRAPH["edges"]:
    BY_DST.setdefault(tuple(e["dst"]), []).append(e)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|<<|>>|::|->|\+\+|--|[^\sA-Za-z0-9_]")

def act(kind, x):
    if kind == "tanh":
        v = math.tanh(x)
    elif kind == "relu":
        v = x if x > 0 else 0.0
    elif kind == "sigmoid":
        v = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))
    else:
        v = x
    return max(-12.0, min(12.0, v))

def step(history, prev):
    cur = {}
    def src_value(src):
        if src[0] == "in":
            idx = len(history) - src[1]
            return 1.0 if idx >= 0 and history[idx] == src[2] else 0.0
        if src[0] == "node":
            return cur.get(src[1], 0.0)
        return prev.get(src[1], 0.0)
    for node in NODES:
        s = node["bias"]
        for e in BY_DST.get(("node", node["id"]), ()):
            s += e["w"] * src_value(e["src"])
        cur[node["id"]] = act(node["act"], s)
    logits = [0.0] * len(VOCAB)
    for (kind, tok), es in BY_DST.items():
        if kind != "out":
            continue
        logits[tok] = sum(e["w"] * src_value(e["src"]) for e in es)
    return logits, cur

def detok(tokens):
    out = " ".join(tokens)
    for a, b in [(" .", "."), (" ,", ","), (" ;", ";"), (" :", ":"), (" )", ")"), (" ]", "]"), (" }", "}"), ("( ", "("), ("[ ", "["), ("{ ", "{")]:
        out = out.replace(a, b)
    return out

def main():
    print("Evolved graph brain ready:", len(NODES), "nodes,", len(GRAPH["edges"]), "edges, taps", GRAPH["taps"])
    print("Try: the cat sat on the | def add(a, b): return | for i in range(")
    while True:
        try:
            line = input("\nprompt> ")
        except EOFError:
            break
        if not line.strip():
            break
        # warm the recurrent state through the prompt (predictions discarded)
        history, prev = [], {}
        for tok in [INDEX.get(t, 1) for t in TOKEN_RE.findall(line)]:
            _, prev = step(history, prev)
            history.append(tok)
        out = []
        for _ in range(24):
            logits, prev = step(history, prev)
            pick = max(range(2, len(logits)), key=lambda i: logits[i])
            history.append(pick)
            out.append(VOCAB[pick])
        print("next:", detok(out[:8]))
        print("grown:", detok(out))

if __name__ == "__main__":
    main()
