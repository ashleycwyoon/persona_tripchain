"""Per-variable credit for Student2: which characters of its answer each variable owns.

With rewards.student2_credit: per_variable, every value of Student2's answer is trained
with the advantage of its own variable instead of the advantage of the whole answer: the
first departure with the departure terms, the other dwells with the dwell terms, the
locations with the location terms, the trip modes with the mode terms, each plus the
realized (feasibility) term they produce together. reasoning2 and the JSON keys keep the
whole answer's advantage. scripts/prepare_policy_updates.py writes the character spans
and scripts/train_group_relative.py maps them to tokens.
"""

from __future__ import annotations

import json
from typing import Any

# Student2 variables and the location_dwell_by_activity / trip_modes values they own.
VARIABLES = ("depart", "dwell", "location", "mode")


def compact(value: Any) -> str:
    """The JSON text of a stored answer, as the GRPO records write it."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def json_spans(value: Any) -> tuple[str, dict[tuple, tuple[int, int]]]:
    """compact(value) and the character span of every nested value, keyed by its path."""
    spans: dict[tuple, tuple[int, int]] = {}
    parts: list[str] = []
    length = 0

    def emit(text: str) -> None:
        nonlocal length
        parts.append(text)
        length += len(text)

    def walk(item: Any, path: tuple) -> None:
        start = length
        if isinstance(item, dict):
            emit("{")
            for index, (key, child) in enumerate(item.items()):
                emit(("," if index else "") + compact(key) + ":")
                walk(child, (*path, key))
            emit("}")
        elif isinstance(item, list):
            emit("[")
            for index, child in enumerate(item):
                if index:
                    emit(",")
                walk(child, (*path, index))
            emit("]")
        else:
            emit(compact(item))
        spans[path] = (start, length)

    walk(value, ())
    text = "".join(parts)
    if text != compact(value):
        raise ValueError("span serialization differs from the stored answer text")
    return text, spans


def student2_spans(output: dict[str, Any]) -> dict[str, list[tuple[int, int]]]:
    """Character spans of each variable's values in the compact text of a Student2 answer."""
    _, spans = json_spans(output)
    owned: dict[str, list[tuple[int, int]]] = {name: [] for name in VARIABLES}
    for index, stay in enumerate(output.get("location_dwell_by_activity") or []):
        key = ("location_dwell_by_activity", index)
        owned["location"].append(spans[(*key, "location")])
        if "depart" in stay:
            owned["depart"].append(spans[(*key, "depart")])
        if "dwell_time_min" in stay:
            # The first stay's dwell is its departure (the dwell format).
            owned["depart" if index == 0 else "dwell"].append(spans[(*key, "dwell_time_min")])
    for index, _ in enumerate(output.get("trip_modes") or []):
        owned["mode"].append(spans[("trip_modes", index)])
    return owned
