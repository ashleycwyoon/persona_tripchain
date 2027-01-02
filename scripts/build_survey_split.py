#!/usr/bin/env python3
"""The surveyed days used for training and evaluation: without impossible answers, split anew.

Reads every person of processed_v3 (days as surveyed) with the demographics of processed_v2ctx
(household, school and work attributes) and

1. leaves out a person whose answers cannot be true (impossible_answer): a trip faster than its
   mode can go, or a child under 13 at work. The distance is the shortest one between any two
   buildings of the two dongs, and five minutes are added to the time, as the survey rounds to
   five minutes, so only clear cases count;
2. drops can_drive where the survey has no answer. A blank is left out of the demographics like
   every other blank, and does not mean no;
3. splits the people 70 / 10 / 20 at random.

Writes processed_v4/{train,validation,test}/{ground_truth_tripmode,demographics_with_residence}.jsonl,
excluded.jsonl with the reason for each person, and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tripchain.common import load_config, read_jsonl, resolve  # noqa: E402
from tripchain.paths import DATA_ROOT  # noqa: E402
from tripchain.trip_distance import TripDistance, haversine_km  # noqa: E402

SPLITS = {"train": 0.7, "validation": 0.1, "test": 0.2}
# Door-to-door speed (km/h) no trip of the mode reaches inside Seoul.
MAX_KMH = {
    "walk": 8,
    "mobility_aid": 8,
    "bicycle": 25,
    "personal_mobility": 25,
    "bus": 50,
    "other_bus": 60,
    "subway": 60,
    **dict.fromkeys(("car_driver", "car_passenger", "taxi", "truck", "motorcycle"), 80),
}
ROUNDING_MIN = 5
# Dongs closer than this are not checked: their buildings are next to each other.
MIN_CENTRE_KM = 1.0
WORKING_AGE = 13


class DongDistance:
    """Shortest distance between the buildings of two dongs; None outside the catalog."""

    def __init__(self, config: dict):
        self.trips = TripDistance.from_config(config)
        catalog = pd.read_parquet(
            resolve(config["paths"]["indexed_poi_catalog"]), columns=["administrative_dong_code", "latitude", "longitude"]
        )
        codes = catalog.administrative_dong_code.astype(str)
        self.points = {code: np.radians(rows[["latitude", "longitude"]].to_numpy()) for code, rows in catalog.groupby(codes)}

    def between(self, origin: dict, destination: dict) -> float | None:
        a, b = self.trips.code(origin), self.trips.code(destination)
        if a not in self.points or b not in self.points:
            return None
        if a == b or haversine_km(self.trips.centroids[a], self.trips.centroids[b]) < MIN_CENTRE_KM:
            return 0.0
        return self.shortest(*sorted((a, b)))

    @lru_cache(maxsize=None)
    def shortest(self, a: str, b: str) -> float:
        best = np.inf
        there = self.points[b]
        for start in range(0, len(self.points[a]), 400):
            here = self.points[a][start : start + 400, None, :]
            h = np.sin((here[..., 0] - there[:, 0]) / 2) ** 2
            h = h + np.cos(here[..., 0]) * np.cos(there[:, 0]) * np.sin((here[..., 1] - there[:, 1]) / 2) ** 2
            best = min(best, float((2 * 6371.0 * np.arcsin(np.sqrt(h))).min()))
        return best


def impossible_answer(day: dict, age: int, distance) -> str | None:
    """Why the surveyed day cannot be true, or None. distance: (location, location) -> km or None."""
    if age < WORKING_AGE and "work" in day["activity_sequence"]:
        return f"work at age {age}"
    stays = day["activities"]
    for here, there, mode in zip(stays, stays[1:], day["trip_modes"]):
        if mode not in MAX_KMH:
            continue
        km = distance(here["location"], there["location"])
        minutes = max(0, there["start_time_min"] - here["start_time_min"] - here["dwell_time_min"])
        if km and km / ((minutes + ROUNDING_MIN) / 60) > MAX_KMH[mode]:
            return f"{mode}: at least {km:.1f} km in {minutes:g} minutes"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/framework_grpo_train_v3group.yaml", help="for the POI catalog")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "processed_v4")
    parser.add_argument("--seed", type=int, default=20270102)
    args = parser.parse_args()

    days, people = {}, {}
    for split in SPLITS:
        for row in read_jsonl(DATA_ROOT / f"processed_v3/{split}/ground_truth_tripmode.jsonl"):
            days[str(row["person_id"])] = row
        for row in read_jsonl(DATA_ROOT / f"processed_v2ctx/{split}/demographics_with_residence.jsonl"):
            facts = {key: value for key, value in row["demographics"].items() if (key, value) != ("can_drive", "unknown")}
            people[str(row["person_id"])] = {**row, "demographics": facts}
    if set(days) != set(people):
        raise SystemExit(f"{len(set(days) ^ set(people))} people have only a day or only demographics")

    distance = DongDistance(load_config(args.config)).between
    reasons = {p: impossible_answer(day, int(people[p]["demographics"]["age"]), distance) for p, day in days.items()}
    kept = sorted((p for p, reason in reasons.items() if reason is None), key=lambda p: (len(p), p))
    shuffled = random.Random(args.seed).sample(kept, len(kept))
    ends = np.cumsum([round(len(kept) * share) for share in list(SPLITS.values())[:-1]])
    chosen = dict(zip(SPLITS, np.split(np.array(shuffled), ends)))

    def write(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    for split, ids in chosen.items():
        members = set(ids.tolist())
        write(args.out / split / "ground_truth_tripmode.jsonl", [days[p] for p in kept if p in members])
        write(args.out / split / "demographics_with_residence.jsonl", [people[p] for p in kept if p in members])
    excluded = [{"person_id": p, "reason": reason} for p, reason in reasons.items() if reason]
    write(args.out / "excluded.jsonl", excluded)
    manifest = {
        "people": len(kept),
        "split_counts": {split: len(ids) for split, ids in chosen.items()},
        "seed": args.seed,
        "excluded": len(excluded),
        "excluded_by": dict(Counter(row["reason"].split(":")[0].split(" at ")[0] for row in excluded)),
        "can_drive_blank": sum("can_drive" not in people[p]["demographics"] for p in kept),
    }
    write(args.out / "manifest.json", [manifest])
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
