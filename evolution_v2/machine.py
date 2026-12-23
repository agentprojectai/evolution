"""The agents' own computer — a small register machine inside the sandbox.

This is Route A's substrate: a real (tiny) computer the agents live with.
They write instruction programs; the machine EXECUTES them for real and
gives real feedback: the output produced, or a fault — division by zero,
bad index, type error, runaway loop — each a concrete "burn" the sandbox
charges energy for, the way pulling a hand from fire is feedback, not a
lesson. Nothing about Python/C++ exists here: this machine's instruction
set is the agents' evolved dialect's physics. (Python/C++ arrive only at
freeze time, as learned knowledge — see language_curriculum.py.)

Machine: registers R0..Rn (one holds any word: int/str/list/dict), a
word-addressed memory M0..Mm, an input value (IN), an output slot, an
emit trace, jump control flow, and a fuel limit. Programs are JSON-safe
lists of instructions. phone.py carries an identical copy of this
interpreter (_execute_machine) so frozen programs run on the phone;
tests cross-check the two on success and fault cases alike.
"""
from __future__ import annotations
import copy
from typing import Dict, List, Optional

_UNSET = object()


class _Fault(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def default_fuel(blueprint: Dict) -> int:
    return 50 + int(blueprint.get("procedure_steps", 4)) * 25 \
        + int(blueprint.get("machine_memory", 16)) * 2


def _apply_transform(op: str, v):
    """One firmware transform: value -> value, or _Fault(TYPE/...)."""
    def need_list():
        if not isinstance(v, list):
            raise _Fault("TYPE_BURN")
        return v
    def need_ints():
        xs = need_list()
        if not all(_is_int(t) for t in xs):
            raise _Fault("TYPE_BURN")
        return xs
    if op == "filter_pos":
        return [t for t in need_ints() if t > 0]
    if op == "filter_even":
        return [t for t in need_ints() if t % 2 == 0]
    if op == "map_sq":
        return [t * t for t in need_ints()]
    if op == "map_abs":
        return [abs(t) for t in need_ints()]
    if op == "map_double":
        return [2 * t for t in need_ints()]
    if op == "map_add1":
        return [t + 1 for t in need_ints()]
    if op == "reverse":
        return list(reversed(need_list()))
    if op == "sum_all":
        return sum(need_ints())
    if op == "len_of":
        if not isinstance(v, (list, str, dict)):
            raise _Fault("TYPE_BURN")
        return len(v)
    if op == "max_of":
        xs = need_ints()
        if not xs:
            raise _Fault("INDEX_BURN")
        return max(xs)
    if op == "min_of":
        xs = need_ints()
        if not xs:
            raise _Fault("INDEX_BURN")
        return min(xs)
    if op == "first_of":
        xs = need_list()
        if not xs:
            raise _Fault("INDEX_BURN")
        return xs[0]
    if op == "last_of":
        xs = need_list()
        if not xs:
            raise _Fault("INDEX_BURN")
        return xs[-1]
    if op == "count_pos":
        return sum(1 for t in need_ints() if t > 0)
    if op == "count_even":
        return sum(1 for t in need_ints() if t % 2 == 0)
    if op == "split_words":
        if not isinstance(v, str):
            raise _Fault("TYPE_BURN")
        return v.split()
    if op == "upper_of":
        if isinstance(v, str):
            return v.upper()
        return [(t.upper() if isinstance(t, str) else t) for t in need_list()]
    if op == "lower_of":
        if isinstance(v, str):
            return v.lower()
        return [(t.lower() if isinstance(t, str) else t) for t in need_list()]
    if op == "word_count":
        if not isinstance(v, str):
            raise _Fault("TYPE_BURN")
        return len(v.split())
    if op == "count_vowels":
        if not isinstance(v, str):
            raise _Fault("TYPE_BURN")
        return sum(1 for c in v if c in "aeiouAEIOU")
    if op == "chars_of":
        if not isinstance(v, str):
            raise _Fault("TYPE_BURN")
        return list(v)
    if op == "join_words":
        return " ".join(str(t) for t in need_list())
    if op == "map_len":
        return [len(t) for t in need_list()]
    if op == "map_first":
        return [(t[0] if isinstance(t, str) and t else "") for t in need_list()]
    if op == "keys_of":
        if not isinstance(v, dict):
            raise _Fault("TYPE_BURN")
        return list(v.keys())
    if op == "values_of":
        if not isinstance(v, dict):
            raise _Fault("TYPE_BURN")
        return list(v.values())
    if op == "values_sum":
        if not isinstance(v, dict):
            raise _Fault("TYPE_BURN")
        return sum(v.values())
    raise _Fault("BAD_OP")


TRANSFORM_OPS = ["filter_pos", "filter_even", "map_sq", "map_abs",
                 "map_double", "map_add1", "reverse", "sum_all", "len_of",
                 "max_of", "min_of", "first_of", "last_of", "count_pos",
                 "count_even", "split_words", "upper_of", "lower_of",
                 "word_count", "count_vowels", "chars_of", "join_words",
                 "map_len", "map_first", "keys_of", "values_of", "values_sum"]


def execute_machine(program: List, x, registers: int = 4,
                    memory_cells: int = 16, fuel: Optional[int] = None) -> Dict:
    """Run a program on input x. Returns a feedback dict:
    {output, status: ok|fault, fault: code|None, pc, steps, trace,
     registers, memory}. Execution NEVER raises — faults are feedback."""
    if fuel is None:
        fuel = 500
    _input = copy.deepcopy(x)
    regs: Dict[str, object] = {f"R{i}": 0 for i in range(max(1, int(registers)))}
    regs["IN"] = _input
    mem: List[object] = [0] * max(1, int(memory_cells))
    out = _UNSET
    trace: List = []
    steps = 0
    pc = 0

    def result(status, fault):
        return {"output": None if out is _UNSET else copy.deepcopy(out),
                "status": status, "fault": fault, "pc": pc, "steps": steps,
                "trace": copy.deepcopy(trace),
                "registers": copy.deepcopy(regs), "memory": copy.deepcopy(mem)}

    def operand(spec):
        if isinstance(spec, list) and len(spec) == 2 and spec[0] == "const":
            return copy.deepcopy(spec[1])
        if isinstance(spec, str) and spec in regs:
            return regs[spec]
        raise _Fault("BAD_OPERAND")

    def dst_reg(spec):
        if isinstance(spec, str) and spec in regs and spec != "IN":
            return spec
        raise _Fault("BAD_REG")

    def mem_idx(spec):
        if isinstance(spec, str) and spec.startswith("M") and spec[1:].isdigit():
            i = int(spec[1:])
            if 0 <= i < len(mem):
                return i
        raise _Fault("BAD_MEM")

    def target(spec):
        if _is_int(spec) and 0 <= spec <= len(program):
            return int(spec)
        raise _Fault("BAD_JUMP")

    while True:
        if pc < 0 or pc > len(program):
            return result("fault", "BAD_JUMP")
        if pc == len(program):
            break
        if steps >= fuel:
            return result("fault", "FUEL_BURN")
        instr = program[pc]
        steps += 1
        next_pc = pc + 1
        try:
            if not isinstance(instr, (list, tuple)) or len(instr) < 1:
                raise _Fault("BAD_OP")
            op = instr[0]
            if op == "halt":
                break
            elif op == "const":
                regs[dst_reg(instr[1])] = copy.deepcopy(instr[2])
            elif op == "copy":
                regs[dst_reg(instr[1])] = copy.deepcopy(operand(instr[2]))
            elif op == "load_in":
                regs[dst_reg(instr[1])] = copy.deepcopy(_input)
            elif op == "load":
                regs[dst_reg(instr[1])] = copy.deepcopy(mem[mem_idx(instr[2])])
            elif op == "store":
                mem[mem_idx(instr[1])] = copy.deepcopy(operand(instr[2]))
            elif op == "store_out":
                out = copy.deepcopy(operand(instr[1]))
            elif op == "emit":
                trace.append(copy.deepcopy(operand(instr[1])))
            elif op in ("add", "sub", "mul", "div", "mod"):
                d = dst_reg(instr[1]); a = regs[d]; b = operand(instr[2])
                if not _is_int(a) or not _is_int(b):
                    raise _Fault("TYPE_BURN")
                if op == "add": regs[d] = a + b
                elif op == "sub": regs[d] = a - b
                elif op == "mul": regs[d] = a * b
                elif op == "div":
                    if b == 0: raise _Fault("DIV_BURN")
                    regs[d] = int(a / b) if abs(a) < 10**15 else (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)
                else:
                    if b == 0: raise _Fault("DIV_BURN")
                    regs[d] = a - int(a / b) * b if abs(a) < 10**15 else a - ((abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)) * b
            elif op in ("inc", "dec"):
                d = dst_reg(instr[1])
                if not _is_int(regs[d]):
                    raise _Fault("TYPE_BURN")
                regs[d] = regs[d] + (1 if op == "inc" else -1)
            elif op == "len":
                regs[dst_reg(instr[1])] = _apply_transform("len_of", operand(instr[2]))
            elif op in TRANSFORM_OPS:
                regs[dst_reg(instr[1])] = _apply_transform(op, operand(instr[2]))
            elif op == "get":
                d = dst_reg(instr[1]); base = operand(instr[2]); idx = operand(instr[3])
                try:
                    regs[d] = copy.deepcopy(base[idx])
                except Exception:
                    raise _Fault("INDEX_BURN")
            elif op == "set_idx":
                d = dst_reg(instr[1]); base = regs[d]; idx = operand(instr[2]); val = operand(instr[3])
                if not isinstance(base, list) or not _is_int(idx) or not (0 <= idx < len(base)):
                    raise _Fault("INDEX_BURN")
                base[idx] = copy.deepcopy(val)
            elif op == "append":
                d = dst_reg(instr[1])
                if not isinstance(regs[d], list):
                    raise _Fault("TYPE_BURN")
                regs[d].append(copy.deepcopy(operand(instr[2])))
            elif op == "jump":
                next_pc = target(instr[1])
            elif op in ("jump_if_pos", "jump_if_neg", "jump_if_zero"):
                v = operand(instr[1])
                if not _is_int(v):
                    raise _Fault("TYPE_BURN")
                take = v > 0 if op == "jump_if_pos" else v < 0 if op == "jump_if_neg" else v == 0
                if take:
                    next_pc = target(instr[2])
            elif op == "jump_if_eq":
                if operand(instr[1]) == operand(instr[2]):
                    next_pc = target(instr[3])
            elif op == "select_pos":
                d = dst_reg(instr[1]); c = operand(instr[2])
                if not _is_int(c):
                    raise _Fault("TYPE_BURN")
                regs[d] = copy.deepcopy(operand(instr[3] if c > 0 else instr[4]))
            else:
                raise _Fault("BAD_OP")
        except _Fault as e:
            return result("fault", e.code)
        except Exception:
            return result("fault", "BAD_OP")
        pc = next_pc
    if out is _UNSET:
        return result("fault", "NO_OUT")
    return result("ok", None)
