"""Architecture-searchable tiny sequence models.

`TinyBrain` (tiny_brain.py) is one fixed design.  Here the *wiring* itself is
a chromosome: how context tokens are mixed (plain window / attention-pool /
exponential-decay recurrence summary / gated window / shared convolution),
how deep the head is (with a residual option), context length, width,
embedding size, decay rate and learning rate.  `arch_search.py` evolves a
population of these wirings, scored by held-out next-token accuracy per
parameter.  The winning wiring is a candidate 'architectural leap' at toy
scale: discovered by selection, then used as the exported language model.
"""
from __future__ import annotations
import math
import random
from typing import Dict, List, Sequence, Tuple

from .tiny_brain import detokenize, encode, tokenize

MIXERS = ["window", "pool", "decay", "gated", "conv"]


def ctx_dim(mixer: str, K: int, E: int) -> int:
    if mixer in ("window", "gated"):
        return K * E
    if mixer == "pool":
        return E
    return 2 * E  # decay, conv: summary/pool + last token


def random_arch(rng: random.Random) -> Dict:
    return {
        "mixer": rng.choices(MIXERS, weights=[0.25, 0.2, 0.2, 0.15, 0.2])[0],
        "layers": rng.choices([1, 2], weights=[0.6, 0.4])[0],
        "context": rng.randint(1, 6),
        "hidden": rng.choice([8, 12, 16, 24, 32, 48]),
        "embed": rng.choice([4, 6, 8, 10, 12]),
        "decay": round(rng.uniform(0.2, 0.95), 3),
        "lr": rng.choice([0.03, 0.05, 0.08, 0.12]),
        "seed": rng.randrange(2 ** 31),
    }


def mutate_arch(arch: Dict, rng: random.Random, rate: float = 0.3) -> Dict:
    a = dict(arch)
    if rng.random() < rate:
        a["mixer"] = rng.choice(MIXERS)
    if rng.random() < rate:
        a["layers"] = 2 if a["layers"] == 1 and rng.random() < 0.6 else 1
    if rng.random() < rate:
        a["context"] = max(1, min(8, a["context"] + rng.choice([-1, 1])))
    if rng.random() < rate:
        a["hidden"] = max(4, min(64, a["hidden"] + rng.choice([-8, -4, 4, 8, 12])))
    if rng.random() < rate:
        a["embed"] = max(2, min(16, a["embed"] + rng.choice([-2, 2])))
    if rng.random() < rate:
        a["decay"] = round(max(0.05, min(0.98, a["decay"] + rng.gauss(0, 0.15))), 3)
    if rng.random() < rate:
        a["lr"] = rng.choice([0.02, 0.03, 0.05, 0.08, 0.12])
    return a


def crossover_arch(a: Dict, b: Dict, rng: random.Random) -> Dict:
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    t = sum(ex)
    return [e / t for e in ex]


class ArchBrain:
    """Next-token model whose context-mixing wiring is part of the config."""

    def __init__(self, vocab: List[str], arch: Dict):
        self.vocab = list(vocab)
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.arch = dict(arch)
        self.mixer, self.layers = arch["mixer"], int(arch["layers"])
        self.context, self.hidden, self.embed = int(arch["context"]), int(arch["hidden"]), int(arch["embed"])
        self.lr = float(arch["lr"])
        self.decay = float(arch.get("decay", 0.7))
        self.seed = int(arch.get("seed", 0))
        rng = random.Random(self.seed)
        V, E, H, K = len(self.vocab), self.embed, self.hidden, self.context
        D = ctx_dim(self.mixer, K, E)
        g = lambda s=0.12: rng.gauss(0.0, s)  # noqa: E731
        self.emb = [[g() for _ in range(E)] for _ in range(V)]
        self.pool_logits = [0.0] * K
        self.Wg = self.bg = None
        self.Wc = self.bc = None
        if self.mixer == "gated":
            sc = math.sqrt(1.0 / E)
            self.Wg = [[rng.gauss(0.0, sc) for _ in range(E)] for _ in range(K * E)]
            self.bg = [0.0] * (K * E)
        if self.mixer == "conv":
            sc = math.sqrt(1.0 / E)
            self.Wc = [[rng.gauss(0.0, sc) for _ in range(E)] for _ in range(E)]
            self.bc = [0.0] * E
        sc1 = math.sqrt(1.0 / max(1, D))
        self.W1 = [[rng.gauss(0.0, sc1) for _ in range(D)] for _ in range(H)]
        self.b1 = [0.0] * H
        self.W1h = self.b1h = None
        if self.layers == 2:
            sch = math.sqrt(1.0 / H)
            self.W1h = [[rng.gauss(0.0, sch) for _ in range(H)] for _ in range(H)]
            self.b1h = [0.0] * H
        sch = math.sqrt(1.0 / H)
        self.Wout = [[rng.gauss(0.0, sch) for _ in range(H)] for _ in range(V)]
        self.bout = [0.0] * V
        self.steps_trained = 0

    # ------------------------------------------------------------- helpers
    def _dense(self, x, W, b):
        out = []
        for i, row in enumerate(W):
            s = b[i]
            for j, xv in enumerate(x):
                s += row[j] * xv
            out.append(s)
        return out

    def _dense_backward(self, grad_y, x, W, b, deriv):
        """Apply grad (already through activation via deriv multipliers),
        update W/b in place, return grad wrt x (using pre-update W per row)."""
        lr = self.lr
        grad_x = [0.0] * len(x)
        for i, row in enumerate(W):
            gv = grad_y[i] * deriv[i]
            if gv == 0.0:
                continue
            for j in range(len(x)):
                grad_x[j] += gv * row[j]
                row[j] -= lr * gv * x[j]
            b[i] -= lr * gv
        return grad_x

    def _pad(self, ctx):
        ctx = list(ctx)[-self.context:]
        return [0] * (self.context - len(ctx)) + ctx

    # ------------------------------------------------------------- forward
    def _forward(self, ctx):
        K, E = self.context, self.embed
        embs = [self.emb[t] for t in ctx]
        cache = {"embs": embs, "ctx": ctx}
        if self.mixer == "window":
            cvec = [v for e in embs for v in e]
        elif self.mixer == "pool":
            alpha = _softmax(self.pool_logits)
            cache["alpha"] = alpha
            cvec = [sum(alpha[p] * embs[p][e] for p in range(K)) for e in range(E)]
        elif self.mixer == "decay":
            w = [self.decay ** (K - 1 - p) for p in range(K)]
            tot = sum(w)
            w = [x / tot for x in w]
            cache["decay_w"] = w
            summary = [sum(w[p] * embs[p][e] for p in range(K)) for e in range(E)]
            cvec = summary + list(embs[-1])
        elif self.mixer == "gated":
            mean_e = [sum(embs[p][e] for p in range(K)) / K for e in range(E)]
            gate_pre = self._dense(mean_e, self.Wg, self.bg)
            gate = [_sigmoid(v) for v in gate_pre]
            xcat = [v for e in embs for v in e]
            cache.update({"mean_e": mean_e, "gate": gate, "xcat": xcat})
            cvec = [xcat[i] * gate[i] for i in range(K * E)]
        elif self.mixer == "conv":
            us = []
            for e_vec in embs:
                pre = self._dense(e_vec, self.Wc, self.bc)
                us.append([math.tanh(v) for v in pre])
            alpha = _softmax(self.pool_logits)
            cache.update({"us": us, "alpha": alpha})
            pool = [sum(alpha[p] * us[p][e] for p in range(K)) for e in range(E)]
            cvec = pool + list(us[-1])
        else:
            raise ValueError(self.mixer)
        cache["cvec"] = cvec
        h1 = [math.tanh(v) for v in self._dense(cvec, self.W1, self.b1)]
        cache["h1"] = h1
        top = h1
        if self.layers == 2:
            pre2 = self._dense(h1, self.W1h, self.b1h)
            h2 = [math.tanh(pre2[i] + h1[i]) for i in range(self.hidden)]
            cache["h2"] = h2
            top = h2
        logits = self._dense(top, self.Wout, self.bout)
        probs = _softmax(logits)
        cache["top"] = top
        return probs, cache

    # ------------------------------------------------------------- backward
    def _mixer_backward(self, grad_ctx, cache):
        K, E = self.context, self.embed
        grad_emb = [[0.0] * E for _ in range(K)]
        embs = cache["embs"]
        if self.mixer == "window":
            for p in range(K):
                for e in range(E):
                    grad_emb[p][e] += grad_ctx[p * E + e]
        elif self.mixer == "pool":
            alpha = cache["alpha"]
            ga = [sum(grad_ctx[e] * embs[p][e] for e in range(E)) for p in range(K)]
            denom = sum(alpha[p] * ga[p] for p in range(K))
            for p in range(K):
                self.pool_logits[p] -= self.lr * alpha[p] * (ga[p] - denom)
                for e in range(E):
                    grad_emb[p][e] += alpha[p] * grad_ctx[e]
        elif self.mixer == "decay":
            w = cache["decay_w"]
            gsum, glast = grad_ctx[:E], grad_ctx[E:]
            for p in range(K):
                for e in range(E):
                    grad_emb[p][e] += w[p] * gsum[e]
            for e in range(E):
                grad_emb[K - 1][e] += glast[e]
        elif self.mixer == "gated":
            gate, xcat, mean_e = cache["gate"], cache["xcat"], cache["mean_e"]
            grad_gate = [grad_ctx[i] * xcat[i] for i in range(K * E)]
            grad_xcat = [grad_ctx[i] * gate[i] for i in range(K * E)]
            deriv = [gate[i] * (1.0 - gate[i]) for i in range(K * E)]
            grad_mean = self._dense_backward(grad_gate, mean_e, self.Wg, self.bg, deriv)
            for p in range(K):
                for e in range(E):
                    grad_emb[p][e] += grad_xcat[p * E + e] + grad_mean[e] / K
        elif self.mixer == "conv":
            us, alpha = cache["us"], cache["alpha"]
            gpool, glast = grad_ctx[:E], grad_ctx[E:]
            ga = [sum(gpool[e] * us[p][e] for e in range(E)) for p in range(K)]
            denom = sum(alpha[p] * ga[p] for p in range(K))
            grad_Wc = [[0.0] * E for _ in range(E)]
            grad_bc = [0.0] * E
            for p in range(K):
                gu = [alpha[p] * gpool[e] for e in range(E)]
                if p == K - 1:
                    gu = [gu[e] + glast[e] for e in range(E)]
                gpre = [gu[e] * (1.0 - us[p][e] * us[p][e]) for e in range(E)]
                for i in range(E):
                    grad_bc[i] += gpre[i]
                    for j in range(E):
                        grad_emb[p][j] += gpre[i] * self.Wc[i][j]
                        grad_Wc[i][j] += gpre[i] * embs[p][j]
                self.pool_logits[p] -= self.lr * alpha[p] * (ga[p] - denom)
            for i in range(E):
                for j in range(E):
                    self.Wc[i][j] -= self.lr * grad_Wc[i][j]
                self.bc[i] -= self.lr * grad_bc[i]
        # apply embedding updates
        ctx = cache["ctx"]
        for p, tid in enumerate(ctx):
            row = self.emb[tid]
            for e in range(E):
                row[e] -= self.lr * grad_emb[p][e]

    def train_step(self, ctx_ids, target):
        probs, cache = self._forward(self._pad(ctx_ids))
        loss = -math.log(max(1e-12, probs[target]))
        grad = list(probs)
        grad[target] -= 1.0
        grad_top = self._dense_backward(grad, cache["top"], self.Wout, self.bout,
                                         [1.0] * len(grad))
        if self.layers == 2:
            h2, h1 = cache["h2"], cache["h1"]
            grad_pre2 = [grad_top[i] * (1.0 - h2[i] * h2[i]) for i in range(self.hidden)]
            grad_h1_from_w = self._dense_backward(grad_pre2, h1, self.W1h, self.b1h,
                                                   [1.0] * self.hidden)
            grad_h1 = [grad_h1_from_w[i] + grad_pre2[i] for i in range(self.hidden)]
        else:
            grad_h1 = grad_top
        h1 = cache["h1"]
        deriv1 = [1.0 - v * v for v in h1]
        grad_ctx = self._dense_backward(grad_h1, cache["cvec"], self.W1, self.b1, deriv1)
        self._mixer_backward(grad_ctx, cache)
        self.steps_trained += 1
        return loss

    def train(self, streams, steps):
        rng = random.Random(self.seed + 424243)
        usable = [(s, w) for s, w in streams if len(s) > self.context + 1]
        if not usable:
            return 0.0
        choices = [s for s, _ in usable]
        weights = [w for _, w in usable]
        losses = []
        base_lr = self.lr
        for step_i in range(steps):
            self.lr = base_lr * (1.0 - 0.5 * step_i / max(1, steps))
            stream = rng.choices(choices, weights=weights, k=1)[0]
            pos = rng.randrange(self.context, len(stream))
            losses.append(self.train_step(stream[pos - self.context:pos], stream[pos]))
        self.lr = base_lr
        tail = losses[-100:] if losses else [0.0]
        return sum(tail) / len(tail)

    def evaluate(self, streams, max_positions=600):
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
            probs, _ = self._forward(self._pad(stream[pos - self.context:pos]))
            if max(range(2, len(probs)), key=lambda i: probs[i]) == stream[pos]:
                correct += 1
        return correct / max(1, len(sample))

    def predict_top(self, prompt: str, k: int = 3):
        ids = encode(tokenize(prompt), self.index)
        probs, _ = self._forward(self._pad(ids))
        order = sorted(range(2, len(probs)), key=lambda i: -probs[i])[:k]
        return [(self.vocab[i], probs[i]) for i in order]

    def generate(self, prompt: str, max_tokens=24, rng=None):
        rng = rng or random.Random(1234)
        ids = encode(tokenize(prompt), self.index)
        out = []
        for _ in range(max_tokens):
            probs, _ = self._forward(self._pad(ids))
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

    def param_count(self):
        V, E, H, K = len(self.vocab), self.embed, self.hidden, self.context
        D = ctx_dim(self.mixer, K, E)
        n = V * E + H * D + H + V * H + V
        if self.layers == 2:
            n += H * H + H
        if self.mixer == "gated":
            n += K * E * E + K * E
        if self.mixer == "conv":
            n += E * E + E
        if self.mixer in ("pool", "conv"):
            n += K
        return n

    def to_dict(self):
        r = lambda m: [[round(v, 6) for v in row] for row in m] if m is not None else None  # noqa: E731
        rv = lambda v: [round(x, 6) for x in v] if v is not None else None  # noqa: E731
        return {"vocab": self.vocab, "arch": self.arch, "emb": r(self.emb),
                "pool_logits": rv(self.pool_logits), "Wg": r(self.Wg), "bg": rv(self.bg),
                "Wc": r(self.Wc), "bc": rv(self.bc), "W1": r(self.W1), "b1": rv(self.b1),
                "W1h": r(self.W1h), "b1h": rv(self.b1h), "Wout": r(self.Wout), "bout": rv(self.bout),
                "steps_trained": self.steps_trained}

    @classmethod
    def from_dict(cls, data):
        brain = cls.__new__(cls)
        brain.vocab = list(data["vocab"])
        brain.index = {t: i for i, t in enumerate(brain.vocab)}
        brain.arch = dict(data["arch"])
        brain.mixer, brain.layers = brain.arch["mixer"], int(brain.arch["layers"])
        brain.context, brain.hidden, brain.embed = brain.arch["context"], brain.arch["hidden"], brain.arch["embed"]
        brain.lr, brain.decay = brain.arch["lr"], brain.arch.get("decay", 0.7)
        brain.seed = brain.arch.get("seed", 0)
        brain.emb, brain.pool_logits = data["emb"], data["pool_logits"]
        brain.Wg, brain.bg, brain.Wc, brain.bc = data.get("Wg"), data.get("bg"), data.get("Wc"), data.get("bc")
        brain.W1, brain.b1 = data["W1"], data["b1"]
        brain.W1h, brain.b1h = data.get("W1h"), data.get("b1h")
        brain.Wout, brain.bout = data["Wout"], data["bout"]
        brain.steps_trained = data.get("steps_trained", 0)
        return brain
