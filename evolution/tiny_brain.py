"""Tiny trainable brains: what 'learning a language' means in this sandbox.

A creature does NOT inherit weights and it does NOT read English.  Its genome
encodes a *brain-builder*: how much context it can look back over (memory),
how wide its hidden layer is (planning/tool genes), how fast it learns within
its lifetime (learning gene), and how many symbols its vocabulary may contain
(language + code + abstraction genes).  During its life the brain is trained
by gradient descent on token streams from the environment — English stories,
Python programs, C++ programs (seed corpora in corpus/, plus procedurally
varied template streams).  Evolution selects brain-builders whose brains
learn fastest per unit energy; lifetime training is billed as energy.

The champion brain-builder (the fittest by validation accuracy) can be
retrained deterministically and exported (`scripts/export_brain.py`) as plain
JSON weights + a dependency-free Python runner that fits on a phone.
"""
from __future__ import annotations
import hashlib
import math
import os
import random
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from .genome import derived

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|<<|>>|::|->|\+\+|--|[^\sA-Za-z0-9_]")
BOS, UNK = "<bos>", "<unk>"


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def detokenize(tokens: Sequence[str]) -> str:
    out = " ".join(tokens)
    for a, b in [(" .", "."), (" ,", ","), (" ;", ";"), (" :", ":"), (" )", ")"),
                 (" ]", "]"), (" }", "}"), ("( ", "("), ("[ ", "["), ("{ ", "{")]:
        out = out.replace(a, b)
    return out.replace("``", '"').replace("''", '"').strip()


def _corpus_dir(explicit=None) -> str:
    if explicit:
        return explicit
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "corpus")


def load_streams(corpus_dir: str = None) -> Dict[str, List[str]]:
    """Whole-file token streams for english / python / cpp (in order)."""
    base = _corpus_dir(corpus_dir)
    streams = {}
    for name in ("english", "python", "cpp"):
        path = os.path.join(base, name + ".txt")
        if os.path.exists(path):
            with open(path) as fh:
                streams[name] = tokenize(fh.read())
    return streams


_NAMES = ["mia", "arjun", "sara", "leo", "nina", "omar", "tara", "ravi", "ena", "kabir"]
_THINGS = ["book", "river stone", "kite", "lantern", "basket of mangoes", "small boat",
           "wooden flute", "garden hat", "paper map", "brass key"]
_PLACES = ["the garden", "the library", "the river bank", "the market", "the school yard", "the hill"]


def augmented_streams(rng: random.Random, per_kind: int = 60) -> List[List[str]]:
    """Procedurally varied template streams: slot-filled English sentences and
    small Python/C++ programs with different names, numbers and bounds."""
    seqs: List[List[str]] = []
    for _ in range(per_kind):
        name, thing, place = rng.choice(_NAMES), rng.choice(_THINGS), rng.choice(_PLACES)
        seqs.append(tokenize(
            f"{name} found a {thing} near {place} in the morning "
            f"{name} carried the {thing} home and showed it to everyone"))
        a, b = rng.randint(2, 19), rng.randint(2, 19)
        seqs.append(tokenize(
            f"def add_{name}(x, y):\n return x + y\nprint(add_{name}({a}, {b}))"))
        seqs.append(tokenize(
            f"def total_{name}(xs):\n total = 0\n for x in xs:\n  total = total + x\n return total"))
        seqs.append(tokenize(
            f"#include <iostream>\nusing namespace std;\nint main() {{\n"
            f" int {name}_sum = 0;\n for (int i = 0; i < {rng.randint(3, 12)}; i++) {{\n"
            f"  {name}_sum = {name}_sum + i;\n }}\n cout << {name}_sum << endl;\n return 0;\n}}"))
    return seqs


def build_vocab(token_lists: Sequence[Sequence[str]], cap: int) -> List[str]:
    counts: Counter = Counter()
    for toks in token_lists:
        counts.update(toks)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = [BOS, UNK] + [tok for tok, _ in ranked[:max(0, cap - 2)]]
    return vocab


def encode(tokens: Sequence[str], index: Dict[str, int]) -> List[int]:
    return [index.get(t, 1) for t in tokens]


def genome_seed(genome: Dict) -> int:
    h = hashlib.sha256(repr(sorted((k, round(float(v), 4)) for k, v in genome.items())).encode())
    return int.from_bytes(h.digest()[:8], "little") % (2 ** 31)


def brain_config(genome: Dict) -> Dict:
    """Decode brain-builder genes -> architecture/training hyperparameters."""
    return {
        "context": 1 + int(genome.get("memory", 0) * 5),                     # 1..6 tokens back
        "hidden": int(8 + genome.get("planning", 0) * 28 + genome.get("tool_use", 0) * 20),
        "embed": int(4 + (genome.get("memory", 0) + genome.get("abstraction", 0)) * 4),
        "lr": 0.015 + genome.get("learning", 0) * 0.07,  # capped: large-vocab brains diverge above ~0.12
        "vocab_cap": int(24 + genome.get("language", 0) * 140
                         + genome.get("code", 0) * 160 + genome.get("abstraction", 0) * 100),
        "seed": genome_seed(genome),
    }


class TinyBrain:
    """One-hidden-layer embedding network for next-token prediction."""

    def __init__(self, vocab: List[str], config: Dict):
        self.vocab = list(vocab)
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.context = int(config["context"])
        self.hidden = int(config["hidden"])
        self.embed = int(config["embed"])
        self.lr = float(config["lr"])
        self.seed = int(config.get("seed", 0))
        rng = random.Random(self.seed)
        V, E, H, K = len(self.vocab), self.embed, self.hidden, self.context
        g = lambda s=0.12: rng.gauss(0.0, s)  # noqa: E731
        self.emb = [[g() for _ in range(E)] for _ in range(V)]
        scale1 = math.sqrt(1.0 / max(1, K * E))
        self.W1 = [[rng.gauss(0.0, scale1) for _ in range(K * E)] for _ in range(H)]
        self.b1 = [0.0] * H
        scale2 = math.sqrt(1.0 / max(1, H))
        self.W2 = [[rng.gauss(0.0, scale2) for _ in range(H)] for _ in range(V)]
        self.b2 = [0.0] * V
        self.steps_trained = 0

    # --------------------------------------------------------------- forward
    def _forward(self, ctx: List[int]):
        K, E, H = self.context, self.embed, self.hidden
        x: List[float] = []
        for tid in ctx:
            x.extend(self.emb[tid])
        h = []
        for i in range(H):
            s = self.b1[i]
            row = self.W1[i]
            for j, xv in enumerate(x):
                s += row[j] * xv
            h.append(math.tanh(s))
        logits = []
        for v in range(len(self.vocab)):
            s = self.b2[v]
            row = self.W2[v]
            for j in range(H):
                s += row[j] * h[j]
            logits.append(s)
        mx = max(logits)
        exps = [math.exp(z - mx) for z in logits]
        tot = sum(exps)
        probs = [e / tot for e in exps]
        return probs, x, h

    def _pad(self, ctx: List[int]) -> List[int]:
        ctx = list(ctx)[-self.context:]
        return [0] * (self.context - len(ctx)) + ctx

    # --------------------------------------------------------------- training
    def train_step(self, ctx_ids: List[int], target: int) -> float:
        probs, x, h = self._forward(self._pad(ctx_ids))
        loss = -math.log(max(1e-12, probs[target]))
        H, E, K, lr = self.hidden, self.embed, self.context, self.lr
        grad = list(probs)
        grad[target] -= 1.0
        grad_h = [0.0] * H
        for v in range(len(self.vocab)):
            gv = grad[v]
            row = self.W2[v]
            for j in range(H):
                grad_h[j] += gv * row[j]
                row[j] -= lr * gv * h[j]
            self.b2[v] -= lr * gv
        grad_x = [0.0] * (K * E)
        for i in range(H):
            gi = grad_h[i] * (1.0 - h[i] * h[i])
            row = self.W1[i]
            for j in range(K * E):
                grad_x[j] += gi * row[j]
                row[j] -= lr * gi * x[j]
            self.b1[i] -= lr * gi
        ctx = self._pad(ctx_ids)
        for pos, tid in enumerate(ctx):
            erow = self.emb[tid]
            base = pos * E
            for e in range(E):
                erow[e] -= lr * grad_x[base + e]
        self.steps_trained += 1
        return loss

    def train(self, streams: List[Tuple[List[int], float]], steps: int) -> float:
        """streams: (token-id stream, sampling weight). Returns mean recent loss."""
        rng = random.Random(self.seed + 999983)
        choices = [s for s, _ in streams]
        weights = [w for _, w in streams]
        usable = [(s, w) for s, w in streams if len(s) > self.context + 1]
        if not usable:
            return 0.0
        choices = [s for s, _ in usable]
        weights = [w for _, w in usable]
        losses: List[float] = []
        base_lr = self.lr
        for step_i in range(steps):
            self.lr = base_lr * (1.0 - 0.5 * step_i / max(1, steps))  # decay to half by block end
            stream = rng.choices(choices, weights=weights, k=1)[0]
            pos = rng.randrange(self.context, len(stream))
            losses.append(self.train_step(stream[pos - self.context:pos], stream[pos]))
        self.lr = base_lr
        tail = losses[-100:] if losses else [0.0]
        return sum(tail) / len(tail)

    def evaluate(self, streams: List[List[int]], max_positions: int = 600) -> float:
        positions = []
        for s in streams:
            for pos in range(self.context, len(s)):
                positions.append((s, pos))
        if not positions:
            return 0.0
        stride = max(1, len(positions) // max_positions)
        sample = positions[::stride][:max_positions]
        correct = 0
        for stream, pos in sample:
            probs, _, _ = self._forward(self._pad(stream[pos - self.context:pos]))
            if max(range(len(probs)), key=lambda i: probs[i]) == stream[pos]:
                correct += 1
        return correct / max(1, len(sample))

    # -------------------------------------------------------------- inference
    def predict_top(self, prompt: str, k: int = 3) -> List[Tuple[str, float]]:
        ids = encode(tokenize(prompt), self.index)
        probs, _, _ = self._forward(self._pad(ids))
        order = sorted(range(2, len(probs)), key=lambda i: -probs[i])[:k]
        return [(self.vocab[i], probs[i]) for i in order]

    def generate(self, prompt: str, max_tokens: int = 24, rng: random.Random = None) -> str:
        rng = rng or random.Random(1234)
        ids = encode(tokenize(prompt), self.index)
        out: List[str] = []
        for _ in range(max_tokens):
            probs, _, _ = self._forward(self._pad(ids))
            total = sum(probs[2:]) or 1.0
            r = rng.random() * total
            acc, pick = 0.0, 2
            for i in range(2, len(probs)):
                acc += probs[i]
                if r <= acc:
                    pick = i
                    break
            ids.append(pick)
            out.append(self.vocab[pick])
        return detokenize(out)

    # ---------------------------------------------------------- serialisation
    def param_count(self) -> int:
        return (len(self.vocab) * self.embed + self.hidden * self.context * self.embed
                + len(self.vocab) * self.hidden + self.hidden + len(self.vocab))

    def to_dict(self) -> Dict:
        r = lambda m: [[round(v, 6) for v in row] for row in m]  # noqa: E731
        return {
            "vocab": self.vocab,
            "config": {"context": self.context, "hidden": self.hidden,
                       "embed": self.embed, "lr": self.lr, "seed": self.seed},
            "emb": r(self.emb), "W1": r(self.W1), "b1": [round(v, 6) for v in self.b1],
            "W2": r(self.W2), "b2": [round(v, 6) for v in self.b2],
            "steps_trained": self.steps_trained,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "TinyBrain":
        brain = cls.__new__(cls)
        brain.vocab = list(data["vocab"])
        brain.index = {t: i for i, t in enumerate(brain.vocab)}
        cfg = data["config"]
        brain.context, brain.hidden, brain.embed = cfg["context"], cfg["hidden"], cfg["embed"]
        brain.lr, brain.seed = cfg.get("lr", 0.1), cfg.get("seed", 0)
        brain.emb, brain.W1 = data["emb"], data["W1"]
        brain.b1, brain.W2, brain.b2 = data["b1"], data["W2"], data["b2"]
        brain.steps_trained = data.get("steps_trained", 0)
        return brain


def prepare_data_for_params(vocab_cap, seed, weights_map, aug_total, corpus_dir=None):
    """Shared data prep: vocab + 85/15 train/val token-id streams.
    weights_map: per-stream sampling weights (english/python/cpp).
    aug_total: TOTAL sampling weight shared by all augmented template streams."""
    files = load_streams(corpus_dir)
    aug_rng = random.Random(seed + 77)
    augmented = augmented_streams(aug_rng, per_kind=40)
    vocab = build_vocab(list(files.values()) + augmented, vocab_cap)
    index = {t: i for i, t in enumerate(vocab)}

    def split(ids):
        cut = max(1, int(len(ids) * 0.85))
        return ids[:cut], ids[cut:]

    train_streams, val_streams = [], []
    for name, toks in files.items():
        tr, va = split(encode(toks, index))
        train_streams.append((tr, weights_map.get(name, 0.3)))
        val_streams.append(va)
    aug_w = aug_total / max(1, len(augmented))
    for seq in augmented:
        tr, va = split(encode(seq, index))
        train_streams.append((tr, aug_w))
        val_streams.append(va)
    return vocab, train_streams, val_streams


def prepare_data(genome: Dict, corpus_dir: str = None):
    """(vocab, train_streams, val_streams, cfg) for a genome's brain-builder."""
    cfg = brain_config(genome)
    weights_map = {
        "english": 0.4 + genome.get("language", 0) * 1.6,
        "python": 0.25 + genome.get("code", 0) * 1.1,
        "cpp": 0.2 + genome.get("code", 0) * 0.9,
    }
    aug_total = 1.2 + (genome.get("language", 0) + genome.get("code", 0)) * 0.8
    vocab, train_streams, val_streams = prepare_data_for_params(
        cfg["vocab_cap"], cfg["seed"], weights_map, aug_total, corpus_dir)
    return vocab, train_streams, val_streams, cfg


def train_brain(genome: Dict, steps: int, corpus_dir: str = None) -> Tuple[TinyBrain, Dict]:
    """Train a fresh brain from a genome's builder genes. Deterministic."""
    vocab, train_streams, val_streams, cfg = prepare_data(genome, corpus_dir)
    brain = TinyBrain(vocab, cfg)
    acc_before = brain.evaluate(val_streams, max_positions=300)
    loss = brain.train(train_streams, steps)
    acc_after = brain.evaluate(val_streams, max_positions=600)
    metrics = {
        "accuracy_before": round(acc_before, 4),
        "accuracy": round(acc_after, 4),
        "loss": round(loss, 4),
        "steps": int(steps),
        "vocab_size": len(vocab),
        "context": cfg["context"], "hidden": cfg["hidden"], "embed": cfg["embed"],
        "params": brain.param_count(),
        "seed": cfg["seed"],
    }
    return brain, metrics


PHONE_RUNNER = '''#!/usr/bin/env python3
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
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\\d+|==|!=|<=|>=|<<|>>|::|->|\\+\\+|--|[^\\sA-Za-z0-9_]")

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
            line = input("\\nprompt> ")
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
'''
