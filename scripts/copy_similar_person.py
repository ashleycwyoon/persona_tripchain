#!/usr/bin/env python3
"""Baseline without a model: give each person the surveyed day of a similar train person.

This is how synthetic populations usually get their activity chains (statistical matching).
People are matched on ATTRIBUTES, the most important first. When fewer than --min-donors train
people agree on all of them, the last attribute is dropped, and so on; one of the remaining is
drawn at random. Home stays move to the person's own home dong; everything else is copied.

Writes student1.jsonl, student2.jsonl and rollouts.jsonl in the format of the Students, with the
surveyed times as the schedule, so scripts/evaluate_population.py and scripts/bootstrap_pair.py
can score the copied days next to generated ones. Feasibility is not judged.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import read_jsonl  # noqa: E402
from tripchain.paths import DATA_ROOT  # noqa: E402

AGES = (13, 19, 25, 35, 45, 55, 65, 75)


def household(facts: dict, key: str) -> int | None:
    return (facts.get("household") or {}).get(key)


ATTRIBUTES = (
    ("occupation", lambda d: d.get("occupation")),
    ("age", lambda d: sum(int(d["age"]) >= edge for edge in AGES)),
    ("workplace", lambda d: (d.get("work") or {}).get("fixed_workplace")),
    ("school", lambda d: d.get("student")),
    ("gender", lambda d: d.get("gender")),
    ("licence", lambda d: d.get("can_drive")),
    ("young children", lambda d: bool((household(d, "children_under_5") or 0) + (household(d, "children_5_to_13") or 0))),
    ("cars", lambda d: min(household(d, "cars") or 0, 2)),
    ("household size", lambda d: min(household(d, "members") or 0, 4)),
    ("income", lambda d: household(d, "monthly_income")),
)


def read_split(data: Path, split: str) -> dict[str, tuple[dict, dict]]:
    """person -> (demographics, surveyed day)"""
    facts = {str(r["person_id"]): r["demographics"] for r in read_jsonl(data / split / "demographics_with_residence.jsonl")}
    return {str(r["person_id"]): (facts[str(r["person_id"])], r) for r in read_jsonl(data / split / "ground_truth_tripmode.jsonl")}


class Donors:
    def __init__(self, people: dict[str, tuple[dict, dict]], min_donors: int):
        self.min_donors = min_donors
        self.groups: dict[tuple, list[str]] = defaultdict(list)
        for person, (facts, _) in people.items():
            key = self.key(facts)
            for length in range(len(ATTRIBUTES) + 1):
                self.groups[key[:length]].append(person)

    @staticmethod
    def key(facts: dict) -> tuple:
        return tuple(read(facts) for _, read in ATTRIBUTES)

    def similar(self, facts: dict) -> tuple[list[str], int]:
        """(train people, number of attributes they share with this person)"""
        key = self.key(facts)
        for length in range(len(ATTRIBUTES), 0, -1):
            group = self.groups.get(key[:length], [])
            if len(group) >= self.min_donors:
                return group, length
        return self.groups[()], 0


def copied_rows(person: str, facts: dict, day: dict) -> tuple[dict, dict, dict]:
    """(student1, student2, rollout) rows of `person` living the surveyed `day` of somebody else."""
    residence = facts["residence"]
    home = {"scope": "seoul", "administrative_dong_name": residence["administrative_dong_name"], "gu": residence["sigungu"]}
    stays, activities = [], []
    for index, stay in enumerate(day["activities"]):
        place = stay["location"]
        place = {"scope": "seoul" if place["sido"] == "Seoul" else "external", **place}
        stays.append(
            {
                "activity_index": index,
                "location": home if stay["activity_type"] == "home" else place,
                "dwell_time_min": stay["dwell_time_min"],
            }
        )
        start = stay["start_time_min"]
        activities.append({"activity_type": stay["activity_type"], "start_min": start, "end_min": start + stay["dwell_time_min"]})
    trips = [
        {"mode": mode, "travel_time_min": there["start_min"] - here["end_min"]}
        for mode, here, there in zip(day["trip_modes"], activities, activities[1:])
    ]
    answer1 = {"activity_sequence": day["activity_sequence"], "persona_bundle": {}, "reasoning1": ""}
    answer2 = {"reasoning2": "", "location_dwell_by_activity": stays, "trip_modes": day["trip_modes"]}
    base = {"person_id": person, "demographics": facts}
    environment = {"status": "copied", "final_trip_chain": {"activities": activities, "trips": trips}}
    trace = {"student1": {"output": answer1}, "student2": {"output": answer2}, "environment": environment}
    return {**base, **answer1}, {**base, **answer1, **answer2}, {"person_id": person, "status": "copied", "decision_trace": trace}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "processed_v4")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-donors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = read_split(args.data, "train")
    donors = Donors(train, args.min_donors)
    rng = random.Random(args.seed)
    shared, rows = Counter(), []
    for person, (facts, _) in read_split(args.data, args.split).items():
        group, length = donors.similar(facts)
        shared[length] += 1
        rows.append(copied_rows(person, facts, train[rng.choice(group)][1]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, column in zip(("student1", "student2", "rollouts"), zip(*rows)):
        (args.output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in column), encoding="utf-8"
        )
    print(f"{len(rows)} people; attributes shared with the donor: {dict(sorted(shared.items(), reverse=True))}")


if __name__ == "__main__":
    main()
