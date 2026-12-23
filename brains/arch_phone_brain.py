#!/usr/bin/env python3
"""Evolved-architecture tiny brain — phone runner (stdlib only).

Copy arch_phone_brain.py and arch_brain.json into the same folder on your
phone, run this file, and type prompt fragments like:
    the cat sat on the | def add(a, b): return | for i in range(
The wiring (context mixer + head) was discovered by evolutionary
architecture search; this runner implements exactly that wiring.
"""
import json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
with open(os.path.join(HERE, "arch_brain.json")) as fh:
    D = json.load(fh)
VOCAB, ARCH = D["vocab"], D["arch"]
INDEX = {t: i for i, t in enumerate(VOCAB)}
K, H, E = ARCH["context"], ARCH["hidden"], ARCH["embed"]
MIXER, LAYERS, DECAY = ARCH["mixer"], ARCH["layers"], ARCH.get("decay", 0.7)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|<<|>>|::|->|\+\+|--|[^\sA-Za-z0-9_]")

def dense(x, W, b):
    return [b[i] + sum(a * c for a, c in zip(W[i], x)) for i in range(len(W))]

def softmax(xs):
    m = max(xs)
    ex = [math.exp(v - m) for v in xs]
    t = sum(ex)
    return [e / t for e in ex]

def forward(ctx):
    ctx = ([0] * K + list(ctx))[-K:]
    embs = [D["emb"][t] for t in ctx]
    if MIXER == "window":
        cvec = [v for e in embs for v in e]
    elif MIXER == "pool":
        alpha = softmax(D["pool_logits"])
        cvec = [sum(alpha[p] * embs[p][e] for p in range(K)) for e in range(E)]
    elif MIXER == "decay":
        w = [DECAY ** (K - 1 - p) for p in range(K)]
        tot = sum(w)
        w = [v / tot for v in w]
        cvec = [sum(w[p] * embs[p][e] for p in range(K)) for e in range(E)] + list(embs[-1])
    elif MIXER == "gated":
        mean_e = [sum(embs[p][e] for p in range(K)) / K for e in range(E)]
        gate = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, v)))) for v in dense(mean_e, D["Wg"], D["bg"])]
        xcat = [v for e in embs for v in e]
        cvec = [xcat[i] * gate[i] for i in range(K * E)]
    elif MIXER == "conv":
        us = [[math.tanh(v) for v in dense(e_vec, D["Wc"], D["bc"])] for e_vec in embs]
        alpha = softmax(D["pool_logits"])
        cvec = [sum(alpha[p] * us[p][e] for p in range(K)) for e in range(E)] + list(us[-1])
    else:
        raise ValueError(MIXER)
    h1 = [math.tanh(v) for v in dense(cvec, D["W1"], D["b1"])]
    top = h1
    if LAYERS == 2:
        pre2 = dense(h1, D["W1h"], D["b1h"])
        top = [math.tanh(pre2[i] + h1[i]) for i in range(H)]
    return softmax(dense(top, D["Wout"], D["bout"]))

def detok(tokens):
    out = " ".join(tokens)
    for a, b in [(" .", "."), (" ,", ","), (" ;", ";"), (" :", ":"), (" )", ")"), (" ]", "]"), (" }", "}"), ("( ", "("), ("[ ", "["), ("{ ", "{")]:
        out = out.replace(a, b)
    return out

def main():
    print("Evolved-architecture brain ready:", ARCH)
    print("Vocab:", len(VOCAB), "tokens. Try: the cat sat on the | def add(a, b): return | for i in range(")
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
            pick = max(range(2, len(probs)), key=lambda i: probs[i])
            ids.append(pick)
            out.append(VOCAB[pick])
        print("next:", detok(out[:8]))
        print("grown:", detok(out))

if __name__ == "__main__":
    main()
