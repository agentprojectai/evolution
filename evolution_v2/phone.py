"""Standalone frozen runtime for the smartphone.

This module deliberately imports NOTHING from the sandbox, the v1 engine,
or the v2 brain. It takes one frozen JSON object (Brain.freeze()) and runs
it: pattern prediction, learned-language translation, and learned
procedures on new inputs. Copy this file + a frozen model to the phone
(e.g. into Termux) and it works offline with the standard library only.

Size/time accounting is honest: model size = compact JSON bytes; steps =
operations actually executed. Keep _execute_ops in sync with
evolution_v2/brain.py — tests cross-check every procedure task.
"""
from __future__ import annotations
import json
from typing import Dict, Optional


def _execute_ops(ops, x):
    v = x
    steps = 0
    for op in ops:
        steps += 1
        try:
            if isinstance(v, dict):
                if op == "keys": v = list(v.keys())
                elif op == "values": v = list(v.values())
                elif op == "values_sum": v = sum(v.values())
                elif op == "keys_count": v = len(v)
                else: return None, steps, False
            elif isinstance(v, str):
                if op == "split_words": v = v.split()
                elif op == "upper": v = v.upper()
                elif op == "lower": v = v.lower()
                elif op == "word_count": v = len(v.split())
                elif op == "count_vowels": v = sum(1 for c in v if c in "aeiouAEIOU")
                elif op == "chars": v = list(v)
                elif op == "reverse_str": v = v[::-1]
                else: return None, steps, False
            elif isinstance(v, list):
                if op == "filter_pos": v = [t for t in v if t > 0]
                elif op == "filter_even": v = [t for t in v if t % 2 == 0]
                elif op == "map_sq": v = [t * t for t in v]
                elif op == "map_abs": v = [abs(t) for t in v]
                elif op == "map_double": v = [2 * t for t in v]
                elif op == "map_add1": v = [t + 1 for t in v]
                elif op == "reverse": v = list(reversed(v))
                elif op == "map_len": v = [len(t) for t in v]
                elif op == "map_first": v = [(t[0] if isinstance(t, str) and t else "") for t in v]
                elif op == "join_space": v = " ".join(str(t) for t in v)
                elif op == "upper": v = [(t.upper() if isinstance(t, str) else t) for t in v]
                elif op == "lower": v = [(t.lower() if isinstance(t, str) else t) for t in v]
                elif op == "sum": v = sum(v)
                elif op == "len": v = len(v)
                elif op == "max": v = max(v) if v else 0
                elif op == "min": v = min(v) if v else 0
                elif op == "first": v = v[0] if v else 0
                elif op == "last": v = v[-1] if v else 0
                elif op == "count_pos": v = sum(1 for t in v if t > 0)
                elif op == "count_even": v = sum(1 for t in v if t % 2 == 0)
                else: return None, steps, False
            elif isinstance(v, int):
                if op == "double": v = 2 * v
                elif op == "inc": v = v + 1
                elif op == "sq": v = v * v
                elif op == "neg": v = -v
                elif op == "abs_int": v = abs(v)
                else: return None, steps, False
            else:
                return None, steps, False
        except Exception:
            return None, steps, False
    return v, steps, True


def _best(counter: Dict):
    top = max(counter.values())
    return sorted([t for t, c in counter.items() if c == top], key=repr)[0]


class PhoneBrain:
    """A frozen v2 brain. `model` is the dict from Brain.freeze()
    (or json.loads of it). No sandbox needed — this is the phone app."""

    def __init__(self, model: Dict):
        if model.get("format") != "v2-frozen/1":
            raise ValueError("not a v2 frozen model")
        self.model = model
        self.blueprint = model["blueprint"]
        self.pattern_exact = {tuple(ctx): {t: c for t, c in ctr}
                              for ctx, ctr in model.get("pattern_exact", [])}
        self.pattern_delta = {tuple(ctx): {t: c for t, c in ctr}
                              for ctx, ctr in model.get("pattern_delta", [])}
        self.signal_to_meaning = {tuple(s): m for m, s in model.get("lexicon", [])}
        self.meaning_to_signal = {m: tuple(s) for m, s in model.get("lexicon", [])}
        self.procedures = {k: list(v) for k, v in model.get("procedures", {}).items()}

    @classmethod
    def from_json(cls, text: str) -> "PhoneBrain":
        return cls(json.loads(text))

    def size_bytes(self) -> int:
        return len(json.dumps(self.model, separators=(",", ":")).encode())

    def predict_next(self, prefix):
        """Predict the next pattern token from learned memory."""
        if not prefix:
            return 0
        C = int(self.blueprint["pattern_context"])
        if float(self.blueprint.get("numeric_generalizer", 0)) > 0.5 \
                and len(prefix) >= 2 and all(isinstance(t, int) for t in prefix):
            deltas = [prefix[i] - prefix[i - 1] for i in range(1, len(prefix))]
            for L in range(min(C, len(deltas)), 0, -1):
                ctx = tuple(deltas[-L:])
                if ctx in self.pattern_delta:
                    return prefix[-1] + _best(self.pattern_delta[ctx])
        for L in range(min(C, len(prefix)), 0, -1):
            ctx = tuple(prefix[-L:])
            if ctx in self.pattern_exact:
                return _best(self.pattern_exact[ctx])
        return prefix[-1]  # honest fallback: least-committed guess

    def decode(self, signal) -> Optional[str]:
        """Heard signal -> meaning, in the language this brain learned."""
        return self.signal_to_meaning.get(tuple(int(s) for s in signal))

    def encode(self, meaning: str):
        """Meaning -> signal in the learned language (None if never learned)."""
        return self.meaning_to_signal.get(meaning)

    def run_procedure(self, name: str, x):
        """Execute a LEARNED program on new input. Returns (value, steps, ok)."""
        ops = self.procedures.get(name)
        if not ops:
            return None, 0, False
        return _execute_ops(ops, x)

    def info(self) -> Dict:
        return {
            "size_bytes": self.size_bytes(),
            "blueprint_max_neurons": int(self.blueprint["max_neurons"]),
            "learned_neurons": int(self.model.get("stats", {}).get("neurons", 0)),
            "words_known": len(self.meaning_to_signal),
            "procedures_known": sorted(self.procedures),
        }
