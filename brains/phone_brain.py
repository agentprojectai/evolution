#!/usr/bin/env python3
"""Tiny evolved brain — phone runner (no dependencies, Python 3 stdlib only).

Copy phone_brain.py and phone_brain.json into the same folder on your phone
(e.g. Pydroid 3 / a-Shell / any Python app), then run this file and type
prompt fragments such as:
    the cat sat on the
    def add(a, b):
    for i in range(
It predicts and continues symbol-by-symbol from the evolved brain's weights.
Type an empty line to quit.
"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
with open(os.path.join(HERE, "phone_brain.json")) as fh:
    D = json.load(fh)
VOCAB, CFG = D["vocab"], D["config"]
INDEX = {t: i for i, t in enumerate(VOCAB)}
K, H, E = CFG["context"], CFG["hidden"], CFG["embed"]
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|<<|>>|::|->|\+\+|--|[^\sA-Za-z0-9_]")

def forward(ctx):
    ctx = ([0] * K + list(ctx))[-K:]
    x = []
    for t in ctx:
        x += D["emb"][t]
    h = []
    for i in range(H):
        s = D["b1"][i] + sum(a * b for a, b in zip(D["W1"][i], x))
        h.append(math.tanh(s))
    logits = [D["b2"][v] + sum(a * b for a, b in zip(D["W2"][v], h)) for v in range(len(VOCAB))]
    m = max(logits)
    ex = [math.exp(z - m) for z in logits]
    tot = sum(ex)
    return [e / tot for e in ex]

def detok(tokens):
    out = " ".join(tokens)
    for a, b in [(" .", "."), (" ,", ","), (" ;", ";"), (" :", ":"), (" )", ")"), (" ]", "]"), (" }", "}"), ("( ", "("), ("[ ", "["), ("{ ", "{")]:
        out = out.replace(a, b)
    return out

def main():
    print("Tiny evolved brain ready. Vocab:", len(VOCAB), "tokens.")
    print("Try prompts like:  the cat sat on the   |   def add(a, b):   |   for i in range(")
    while True:
        try:
            line = input("\nprompt> ")
        except EOFError:
            break
        if not line.strip():
            break
        ids = [INDEX.get(t, 1) for t in TOKEN_RE.findall(line)]
        out = []
        for _ in range(24):
            probs = forward(ids)
            pick = max(range(len(probs)), key=lambda i: probs[i])
            ids.append(pick)
            out.append(VOCAB[pick])
        print("next:", detok(out[:8]))
        print("grown:", detok(out))

if __name__ == "__main__":
    main()
