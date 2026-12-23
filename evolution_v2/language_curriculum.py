"""Freeze-time language teaching — Python/C++ as LIFETIME knowledge.

User design decision (Route A + freeze-lifetime languages):

  * Blueprint evolution in the sandbox NEVER sees Python or C++. What
    evolves is pure: brain-plan capacities and learning machinery, in the
    agents' own tool-operation dialect, plus culture.
  * Python/C++ are introduced only in the lifetime where the model is
    frozen for the phone: each learned procedure is taught its Python
    and C++ rendering (via the standalone renderers in phone.py) and
    stored as LEARNED knowledge (`Brain.learned_languages`) inside the
    frozen model. The blueprint is not touched — verified by deepcopy
    comparison — and sandbox agents always have empty learned_languages.

So the frozen phone model *knows* Python/C++ the way a grown human knows
a second language learned in life, while its blueprint remains the purely
evolved one.
"""
from __future__ import annotations
import copy
import json
from typing import Dict

from .phone import PhoneBrain


def teach_languages(brain) -> Dict:
    """Teach Python/C++ renderings of every procedure this brain knows.

    Mutates only brain.learned_languages (lifetime knowledge). Returns
    teaching stats; the blueprint is guaranteed unchanged."""
    before = copy.deepcopy(brain.blueprint)
    phone = PhoneBrain(brain.freeze())  # renderers work from procedures alone
    taught: Dict[str, Dict[str, str]] = {}
    for name in sorted(phone.procedures):
        entry: Dict[str, str] = {}
        py = phone.render_python(name)
        if py:
            entry["python"] = py
        cpp = phone.render_cpp(name)
        if cpp:
            entry["cpp"] = cpp
        if entry:
            taught[name] = entry
    brain.learned_languages = taught
    assert brain.blueprint == before, "language teaching must not touch the blueprint"
    return {
        "procedures_taught": len(taught),
        "python": sum(1 for e in taught.values() if e.get("python")),
        "cpp": sum(1 for e in taught.values() if e.get("cpp")),
        "blueprint_unchanged": brain.blueprint == before,
        "taught_bytes": len(json.dumps(taught).encode()),
    }
