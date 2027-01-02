#!/usr/bin/env python3
"""The SFT examples of both Students: surveyed days with the Teacher's texts.

  Student1  demographics -> persona_bundle, reasoning1, activity_sequence
  Student2  demographics, activity_sequence, persona_bundle, reasoning1
            -> reasoning2, location_dwell_by_activity, trip_modes

Reads <data>/{train,validation} (scripts/build_survey_split.py) and the label shards of
scripts/run_teacher.py. The answers are in the format the Students are run with: Student2
gives the first departure as a clock time and no time for the last stay
(tripchain/stay_times.py). Every example passes the validation of the generated answers.

Writes <data>/sft/{student1,student2}/{train,validation}.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import OUTPUT_ORDERS, ordered_output, read_jsonl  # noqa: E402
from tripchain.inference import (  # noqa: E402
    build_student2_user,
    load_location_whitelist,
    validate_student1,
    validate_student2,
)
from tripchain.paths import DATA_ROOT, SHARED_DATA_ROOT  # noqa: E402
from tripchain.stay_times import to_depart  # noqa: E402

PERSONA = ("professional_persona", "family_persona", "persona", "hobbies_and_interests_list")
STUDENT1_ORDER, STUDENT2_ORDER = OUTPUT_ORDERS["reason_first_tripmode"]


def model_location(location: dict) -> dict:
    """The place as Student2 names it: the dong in Seoul, the city or county outside."""
    if location["sido"] == "Seoul":
        return {
            "scope": "seoul",
            "administrative_dong_name": location["administrative_dong_name"],
            "gu": location["gu"],
        }
    return {"scope": "external", "sido": location["sido"], "sigungu": location["gu"]}


def examples(demographics: dict, day: dict, label: dict, whitelist: dict) -> tuple[dict, dict]:
    """(Student1 example, Student2 example) of one person."""
    sequence = day["activity_sequence"]
    answer1 = {
        "activity_sequence": sequence,
        "persona_bundle": {key: label[key] for key in PERSONA},
        "reasoning1": label["reasoning1"],
    }
    stays = [
        {"activity_index": i, "location": model_location(stay["location"]), "dwell_time_min": stay["dwell_time_min"]}
        for i, stay in enumerate(day["activities"])
    ]
    answer2 = {
        "reasoning2": label["reasoning2"],
        "location_dwell_by_activity": to_depart(stays),
        "trip_modes": day["trip_modes"],
    }
    validate_student1(answer1)
    validate_student2(answer2, sequence, whitelist, "depart")
    if len(day["trip_modes"]) != len(sequence) - 1:
        raise ValueError("the number of trips does not fit the activities")
    return (
        example(day, {"demographics": demographics}, ordered_output(answer1, STUDENT1_ORDER)),
        example(day, build_student2_user({"demographics": demographics, **answer1}), ordered_output(answer2, STUDENT2_ORDER)),
    )


def example(day: dict, user: dict, answer: dict) -> dict:
    text = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return {
        "person_id": str(day["person_id"]),
        "messages": [{"role": "user", "content": text(user)}, {"role": "assistant", "content": text(answer)}],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, nargs="+", required=True, help="shards of scripts/run_teacher.py")
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "processed_v4")
    parser.add_argument(
        "--whitelist",
        type=Path,
        default=SHARED_DATA_ROOT / "tripchain_1015/processed/ktdb_location_whitelist.json",
    )
    args = parser.parse_args()

    labels = {str(row["person_id"]): row for path in args.labels for row in read_jsonl(path)}
    whitelist = load_location_whitelist(args.whitelist)
    for split in ("train", "validation"):
        facts = {
            str(row["person_id"]): row["demographics"]
            for row in read_jsonl(args.data / split / "demographics_with_residence.jsonl")
        }
        days = list(read_jsonl(args.data / split / "ground_truth_tripmode.jsonl"))
        missing = [day["person_id"] for day in days if str(day["person_id"]) not in labels]
        if missing:
            raise SystemExit(f"{split}: {len(missing)} people have no Teacher label, e.g. {missing[:5]}")
        rows = []
        for day in days:
            person = str(day["person_id"])
            try:
                rows.append(examples(facts[person], day, labels[person], whitelist))
            except ValueError as error:
                raise SystemExit(f"person_id={person}: {error}") from error
        for name, column in zip(("student1", "student2"), zip(*rows)):
            path = args.data / "sft" / name / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in column), encoding="utf-8")
            print(f"{len(column)} examples -> {path}")


if __name__ == "__main__":
    main()
