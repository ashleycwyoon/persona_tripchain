"""The times of Student2's stays (location_dwell_by_activity items).

Two answer formats (`inference.student2_time_format`):

  dwell   every stay has dwell_time_min (the stay length in minutes).
  depart  the first stay has `depart`, the clock time the person leaves it ("07:30");
          the stays in between have dwell_time_min; the last stay has no time, since
          it runs to the end of the day (scheduling.final_home_residual). A day of one
          stay has no time at all.

The day starts at the day origin (scheduling.day_origin_hour, 03:00), so a departure
at 07:30 is the end of a first stay of 270 minutes, and a clock time before the origin
falls on the next calendar day (01:30 is 1,350 minutes after it).
"""

from __future__ import annotations

import re
from typing import Any

DAY_ORIGIN_HOUR = 3
TIME_FORMATS = ("dwell", "depart")
CLOCK = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def time_format(config: dict[str, Any]) -> str:
    """inference.student2_time_format of a run config (dwell when unset)."""
    name = (config.get("inference") or {}).get("student2_time_format", "dwell")
    if name not in TIME_FORMATS:
        raise ValueError(f"unknown inference.student2_time_format: {name}")
    return name


def clock_minutes(clock: str, origin_hour: float = DAY_ORIGIN_HOUR) -> int:
    """Minutes after the day origin of an HH:MM clock time."""
    match = CLOCK.match(clock) if isinstance(clock, str) else None
    if not match:
        raise ValueError(f"invalid clock time: {clock!r}")
    return (int(match[1]) * 60 + int(match[2]) - round(origin_hour * 60)) % 1440


def clock_text(minutes: float, origin_hour: float = DAY_ORIGIN_HOUR) -> str:
    """HH:MM of a time given in minutes after the day origin."""
    total = (round(minutes) + round(origin_hour * 60)) % 1440
    return f"{total // 60:02d}:{total % 60:02d}"


def time_keys(index: int, count: int, name: str) -> set[str]:
    """The time key a stay carries in an answer of `count` stays."""
    if name == "dwell":
        return {"dwell_time_min"}
    if count == 1 or index == count - 1:
        return set()
    return {"depart"} if index == 0 else {"dwell_time_min"}


def check_times(spatial: list[dict[str, Any]], name: str) -> None:
    """Raise ValueError unless each stay carries exactly its valid time key (other keys are the caller's)."""
    for index, item in enumerate(spatial):
        expected = time_keys(index, len(spatial), name)
        present = set(item) & {"dwell_time_min", "depart"}
        if present != expected:
            raise ValueError(f"stay {index} has time keys {sorted(present)}, expected {sorted(expected)}")
        if "dwell_time_min" in item and (not isinstance(item["dwell_time_min"], int) or item["dwell_time_min"] < 0):
            raise ValueError(f"invalid dwell_time_min at {index}")
        if "depart" in item:
            clock_minutes(item["depart"])


def with_dwell(spatial: list[dict[str, Any]], origin_hour: float = DAY_ORIGIN_HOUR) -> list[dict[str, Any]]:
    """Copies of the stays with dwell_time_min wherever the answer fixes it.

    A first stay's `depart` becomes its dwell (minutes after the origin); a last stay
    without a time stays without dwell_time_min. Stays in the dwell format pass unchanged.
    """
    out = []
    for item in spatial:
        item = dict(item)
        if "depart" in item:
            item["dwell_time_min"] = clock_minutes(item.pop("depart"), origin_hour)
        out.append(item)
    return out


def to_depart(spatial: list[dict[str, Any]], origin_hour: float = DAY_ORIGIN_HOUR) -> list[dict[str, Any]]:
    """Stays of the dwell format in the depart format (the first stay starts at the origin)."""
    out = []
    for index, item in enumerate(spatial):
        item = dict(item)
        dwell = item.pop("dwell_time_min")
        if len(spatial) > 1 and index == 0:
            item["depart"] = clock_text(dwell, origin_hour)
        elif 0 < index < len(spatial) - 1:
            item["dwell_time_min"] = dwell
        out.append(item)
    return out
