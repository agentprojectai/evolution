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



# --------------------------------------------------------------------------
# Freeze-time language renderers: learned procedures (tool-op sequences in
# the agents' own evolved dialect) rendered as real Python / C++ source.
# These are KNOWLEDGE taught only when a model is frozen (see
# language_curriculum.py) — the sandbox/evolution never sees Python/C++.
# --------------------------------------------------------------------------
_TRANSITIONS = {
    "list_int": {"filter_pos": "list_int", "filter_even": "list_int",
                 "map_sq": "list_int", "map_abs": "list_int",
                 "map_double": "list_int", "map_add1": "list_int",
                 "reverse": "list_int", "sum": "int", "len": "int",
                 "max": "int", "min": "int", "first": "int",
                 "last": "int", "count_pos": "int", "count_even": "int"},
    "list_str": {"upper": "list_str", "lower": "list_str",
                 "map_first": "list_str", "reverse": "list_str",
                 "map_len": "list_int", "join_space": "str",
                 "len": "int", "first": "str"},
    "str": {"split_words": "list_str", "upper": "str", "lower": "str",
            "reverse_str": "str", "word_count": "int",
            "count_vowels": "int", "chars": "list_str"},
    "dict": {"keys": "list_str", "values": "list_int",
             "values_sum": "int", "keys_count": "int"},
    "int": {"double": "int", "inc": "int", "sq": "int",
            "neg": "int", "abs_int": "int"},
}
_CPP_TYPE = {"list_int": "std::vector<long long>",
             "list_str": "std::vector<std::string>",
             "str": "std::string", "int": "long long",
             "dict": "std::map<std::string, long long>"}
_KNOWN_KIND = {
    "sum_list": "list_int", "count_even": "list_int", "count_pos": "list_int",
    "positive_sum": "list_int", "sum_squares": "list_int",
    "sum_abs": "list_int", "double_positive": "list_int", "len_list": "list_int",
    "word_count": "str", "count_vowels": "str", "shout": "str",
    "initials": "str", "longest_word": "str",
    "total_values": "dict", "key_count": "dict",
}


def _infer_kind(name, ops):
    if name in _KNOWN_KIND:
        return _KNOWN_KIND[name]
    if not ops:
        return "list_int"
    first = ops[0]
    if first in ("keys", "values", "values_sum", "keys_count"):
        return "dict"
    if first in ("split_words", "word_count", "count_vowels", "chars", "reverse_str"):
        return "str"
    if first in ("map_len", "map_first", "join_space"):
        return "list_str"
    return "list_int"


def _plan(name, ops, input_kind):
    state = input_kind or _infer_kind(name, ops)
    steps = []
    for op in ops:
        nxt = _TRANSITIONS.get(state, {}).get(op)
        if nxt is None:
            return None
        steps.append((op, state, nxt))
        state = nxt
    return steps, state


def _py_expr(op, state, cur):
    if op == "filter_pos": return f"[x for x in {cur} if x > 0]"
    if op == "filter_even": return f"[x for x in {cur} if x % 2 == 0]"
    if op == "map_sq": return f"[x * x for x in {cur}]"
    if op == "map_abs": return f"[abs(x) for x in {cur}]"
    if op == "map_double": return f"[2 * x for x in {cur}]"
    if op == "map_add1": return f"[x + 1 for x in {cur}]"
    if op == "reverse": return f"list(reversed({cur}))"
    if op == "map_len": return f"[len(x) for x in {cur}]"
    if op == "map_first": return f"[(x[0] if x else '') for x in {cur}]"
    if op == "join_space": return f"' '.join(str(x) for x in {cur})"
    if op == "upper":
        return f"{cur}.upper()" if state == "str" else f"[x.upper() if isinstance(x, str) else x for x in {cur}]"
    if op == "lower":
        return f"{cur}.lower()" if state == "str" else f"[x.lower() if isinstance(x, str) else x for x in {cur}]"
    if op == "sum": return f"sum({cur})"
    if op == "len": return f"len({cur})"
    if op == "max": return f"max({cur}, default=0)"
    if op == "min": return f"min({cur}, default=0)"
    if op == "first":
        return f"({cur}[0] if {cur} else '')" if state == "list_str" else f"({cur}[0] if {cur} else 0)"
    if op == "last":
        return f"({cur}[-1] if {cur} else '')" if state == "list_str" else f"({cur}[-1] if {cur} else 0)"
    if op == "count_pos": return f"sum(1 for x in {cur} if x > 0)"
    if op == "count_even": return f"sum(1 for x in {cur} if x % 2 == 0)"
    if op == "split_words": return f"{cur}.split()"
    if op == "word_count": return f"len({cur}.split())"
    if op == "count_vowels": return f"sum(1 for c in {cur} if c in 'aeiouAEIOU')"
    if op == "chars": return f"list({cur})"
    if op == "reverse_str": return f"{cur}[::-1]"
    if op == "keys": return f"list({cur}.keys())"
    if op == "values": return f"list({cur}.values())"
    if op == "values_sum": return f"sum({cur}.values())"
    if op == "keys_count": return f"len({cur})"
    if op == "double": return f"(2 * {cur})"
    if op == "inc": return f"({cur} + 1)"
    if op == "sq": return f"({cur} * {cur})"
    if op == "neg": return f"(-{cur})"
    if op == "abs_int": return f"abs({cur})"
    return None


def _sanitize(name):
    out = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))
    return out if out and not out[0].isdigit() else "proc_" + out


def render_python_source(name, ops, input_kind=None):
    planned = _plan(name, ops, input_kind)
    if planned is None:
        return None
    steps, _final = planned
    arg = "xs" if steps and steps[0][1].startswith("list") else         ("s" if steps and steps[0][1] == "str" else "d" if steps and steps[0][1] == "dict" else "x")
    lines = [f"def {_sanitize(name)}({arg}):", f"    v0 = {arg}"]
    for i, (op, st, _nxt) in enumerate(steps):
        expr = _py_expr(op, st, f"v{i}")
        if expr is None:
            return None
        lines.append(f"    v{i + 1} = {expr}")
    lines.append(f"    return v{len(steps)}")
    return "\n".join(lines) + "\n"


def _cpp_lines(op, state, cur, out, nxt):
    NT = _CPP_TYPE[nxt]
    if state in ("list_int", "list_str"):
        if op in ("filter_pos", "filter_even", "map_sq", "map_abs",
                  "map_double", "map_add1"):
            cond = {"filter_pos": "if (x > 0)", "filter_even": "if (x % 2 == 0)"}.get(op, "")
            expr = {"map_sq": "x * x", "map_abs": "std::llabs(x)",
                    "map_double": "2 * x", "map_add1": "x + 1"}.get(op)
            body = (f"{out}.push_back(x);" if cond
                    else f"{out}.push_back({expr});")
            stmt = f"for (auto x : {cur}) {cond} {body}" if cond else f"for (auto x : {cur}) {body}"
            return [f"{NT} {out};", stmt]
        if op == "reverse":
            return [f"{NT} {out}({cur}.rbegin(), {cur}.rend());"]
        if op == "map_len":
            return [f"{NT} {out};", f"for (auto &x : {cur}) {out}.push_back((long long)x.size());"]
        if op == "map_first":
            return [f"{NT} {out};", f"for (auto &x : {cur}) {out}.push_back(x.empty() ? std::string() : std::string(1, x[0]));"]
        if op == "join_space":
            return [f"std::string {out};",
                    f"for (std::size_t i = 0; i < {cur}.size(); ++i) {{ if (i) {out} += ' '; {out} += {cur}[i]; }}"]
        if op in ("upper", "lower"):
            fn = "std::toupper" if op == "upper" else "std::tolower"
            return [f"{NT} {out} = {cur};",
                    f"for (auto &x : {out}) for (char &c : x) c = {fn}((unsigned char)c);"]
        if op == "sum":
            return [f"long long {out} = 0;", f"for (auto x : {cur}) {out} += x;"]
        if op == "len":
            return [f"long long {out} = (long long){cur}.size();"]
        if op in ("max", "min"):
            fn = "max_element" if op == "max" else "min_element"
            return [f"long long {out} = {cur}.empty() ? 0 : *std::{fn}({cur}.begin(), {cur}.end());"]
        if op == "first":
            if nxt == "str":
                return [f"std::string {out} = {cur}.empty() ? std::string() : {cur}.front();"]
            return [f"long long {out} = {cur}.empty() ? 0 : {cur}.front();"]
        if op == "last":
            if nxt == "str":
                return [f"std::string {out} = {cur}.empty() ? std::string() : {cur}.back();"]
            return [f"long long {out} = {cur}.empty() ? 0 : {cur}.back();"]
        if op == "count_pos":
            return [f"long long {out} = 0;", f"for (auto x : {cur}) if (x > 0) ++{out};"]
        if op == "count_even":
            return [f"long long {out} = 0;", f"for (auto x : {cur}) if (x % 2 == 0) ++{out};"]
        return None
    if state == "str":
        if op == "split_words":
            return ["std::stringstream ss(" + cur + ");", f"{NT} {out}; std::string w;",
                    f"while (ss >> w) {out}.push_back(w);"]
        if op in ("upper", "lower"):
            fn = "std::toupper" if op == "upper" else "std::tolower"
            return [f"std::string {out} = {cur};",
                    f"for (char &c : {out}) c = {fn}((unsigned char)c);"]
        if op == "word_count":
            return ["std::stringstream ss(" + cur + ");", f"long long {out} = 0; std::string w;",
                    f"while (ss >> w) ++{out};"]
        if op == "count_vowels":
            return [f"long long {out} = 0;",
                    'for (char c : ' + cur + ') if (std::string("aeiouAEIOU").find(c) != std::string::npos) ++' + out + ';']
        if op == "chars":
            return [f"{NT} {out};", f"for (char c : {cur}) {out}.push_back(std::string(1, c));"]
        if op == "reverse_str":
            return [f"std::string {out}({cur}.rbegin(), {cur}.rend());"]
        return None
    if state == "dict":
        if op == "keys":
            return [f"{NT} {out};", f"for (auto &kv : {cur}) {out}.push_back(kv.first);"]
        if op == "values":
            return [f"{NT} {out};", f"for (auto &kv : {cur}) {out}.push_back(kv.second);"]
        if op == "values_sum":
            return [f"long long {out} = 0;", f"for (auto &kv : {cur}) {out} += kv.second;"]
        if op == "keys_count":
            return [f"long long {out} = (long long){cur}.size();"]
        return None
    if state == "int":
        expr = {"double": f"2 * {cur}", "inc": f"{cur} + 1",
                "sq": f"{cur} * {cur}", "neg": f"-{cur}",
                "abs_int": f"std::llabs({cur})"}.get(op)
        return [f"long long {out} = {expr};"] if expr else None
    return None


def render_cpp_source(name, ops, input_kind=None):
    planned = _plan(name, ops, input_kind)
    if planned is None:
        return None
    steps, final = planned
    if not steps:
        return None
    ptype = _CPP_TYPE[steps[0][1]]
    lines = ["#include <bits/stdc++.h>", "using namespace std;", "",
             f"{_CPP_TYPE[final]} {_sanitize(name)}({ptype} v0) {{"]
    for i, (op, st, nxt) in enumerate(steps):
        block = _cpp_lines(op, st, f"v{i}", f"v{i + 1}", nxt)
        if block is None:
            return None
        lines.extend("    " + ln for ln in block)
    lines.append(f"    return v{len(steps)};")
    lines.append("}")
    return "\n".join(lines) + "\n"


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
        self.learned_languages = model.get("learned_languages") or {}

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

    def render_python(self, name: str, input_kind=None):
        """Real Python source for a learned procedure. If Python was taught
        at freeze time, the stored learned source is returned verbatim."""
        taught = (self.learned_languages.get(name) or {}).get("python")
        if taught:
            return taught
        ops = self.procedures.get(name)
        return render_python_source(name, ops, input_kind) if ops else None

    def render_cpp(self, name: str, input_kind=None):
        """Real C++ source for a learned procedure (ARM-portable C++17)."""
        taught = (self.learned_languages.get(name) or {}).get("cpp")
        if taught:
            return taught
        ops = self.procedures.get(name)
        return render_cpp_source(name, ops, input_kind) if ops else None

    def info(self) -> Dict:
        return {
            "size_bytes": self.size_bytes(),
            "blueprint_max_neurons": int(self.blueprint["max_neurons"]),
            "learned_neurons": int(self.model.get("stats", {}).get("neurons", 0)),
            "words_known": len(self.meaning_to_signal),
            "procedures_known": sorted(self.procedures),
            "target": "arm64 (pure Python / portable C++17; ARM64 execution, native on ARM phones)",
            "python_procedures": sorted(n for n, e in self.learned_languages.items() if e.get("python")),
            "cpp_procedures": sorted(n for n, e in self.learned_languages.items() if e.get("cpp")),
        }
