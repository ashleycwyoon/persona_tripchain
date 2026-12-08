#!/usr/bin/env python3
"""Train candidates drawn again for groups whose first candidates were the same.

GRPO compares the candidates of one prompt; when they agree there is nothing to compare,
and an answer the policy rarely gives cannot be learned from candidates that do not contain
it. Two groups are drawn again until a candidate differs (scripts/run_v3_extra_candidates.sh):

sequences   People whose Student1 samples all have one activity sequence. Writes their
            demographics rows (the Student1 input) and that sequence per person.
departures  Student1 outputs with a trip whose Student2 samples all leave home in the same
            half hour (the first dwell). Writes those Student1 rows and that half hour per person.
accept      Splits a new try: rows that differ from the recorded value are appended to
            --accepted, the people without one are written for the next try.

The extra candidates go to prepare_policy_updates.py --extra-rollouts: they are scored and
trained on but not counted as samples of the policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tripchain.stay_times import with_dwell  # noqa: E402

HALF_HOUR = 30


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sequence(row: dict) -> str:
    return "-".join(row.get("activity_sequence") or [])


def departure(row: dict) -> str:
    """Half hour of the first departure, counted from the day origin."""
    return str(int(float(with_dwell(row["location_dwell_by_activity"])[0].get("dwell_time_min") or 0) // HALF_HOUR))


def ok(row: dict) -> bool:
    return row.get("status") == "ok"


def sequences(args) -> None:
    samples = [{str(row["person_id"]): sequence(row) for row in read(path) if ok(row)} for path in args.student1]
    same = {
        person: value
        for person, value in samples[0].items()
        if all(sample.get(person) == value for sample in samples[1:])
    }
    write(args.people, [row for row in read(args.demographics) if str(row["person_id"]) in same])
    args.values.write_text(json.dumps(same), encoding="utf-8")
    print(f"same activity sequence in {len(samples)} samples: {len(same)} of {len(samples[0])} people")


def departures(args) -> None:
    source = [row for row in read(args.student1) if ok(row) and len(row.get("activity_sequence") or []) > 1]
    samples = [
        {str(row["person_id"]): departure(row) for row in read(path) if ok(row) and row.get("location_dwell_by_activity")}
        for path in args.student2
    ]
    same = {
        person: value
        for person, value in samples[0].items()
        if all(sample.get(person) == value for sample in samples[1:])
    }
    kept = [row for row in source if str(row["person_id"]) in same]
    write(args.people, kept)
    args.values.write_text(json.dumps({str(row["person_id"]): same[str(row["person_id"])] for row in kept}), encoding="utf-8")
    print(f"same departure half hour in {len(samples)} samples: {len(kept)} of {len(source)} Student1 outputs with a trip")


def accept(args) -> None:
    values = json.loads(args.values.read_text(encoding="utf-8"))
    key = sequence if args.kind == "sequence" else departure
    tried = {str(row["person_id"]): row for row in read(args.tried) if ok(row)}
    already = {str(row["person_id"]) for row in read(args.accepted)}
    new = [
        row
        for person, row in tried.items()
        if person in values and person not in already and (args.kind == "sequence" or row.get("location_dwell_by_activity"))
        and key(row) != values[person]
    ]
    with args.accepted.open("a", encoding="utf-8") as handle:
        for row in new:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    done = already | {str(row["person_id"]) for row in new}
    remaining = [row for row in read(args.source) if str(row["person_id"]) in values and str(row["person_id"]) not in done]
    write(args.people, remaining)
    print(f"accepted {len(new)} of {len(tried)} tried; {len(done)} of {len(values)} have a different candidate, {len(remaining)} remain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("sequences")
    command.add_argument("--student1", nargs="+", type=Path, required=True)
    command.add_argument("--demographics", type=Path, required=True)
    command.add_argument("--people", type=Path, required=True)
    command.add_argument("--values", type=Path, required=True)
    command.set_defaults(run=sequences)
    command = commands.add_parser("departures")
    command.add_argument("--student1", type=Path, required=True)
    command.add_argument("--student2", nargs="+", type=Path, required=True)
    command.add_argument("--people", type=Path, required=True, help="the Student1 rows to draw Student2 again for")
    command.add_argument("--values", type=Path, required=True)
    command.set_defaults(run=departures)
    command = commands.add_parser("accept")
    command.add_argument("--kind", choices=("sequence", "departure"), required=True)
    command.add_argument("--tried", type=Path, required=True)
    command.add_argument("--values", type=Path, required=True)
    command.add_argument("--accepted", type=Path, required=True)
    command.add_argument("--source", type=Path, required=True, help="rows of every selected person (the first --people file)")
    command.add_argument("--people", type=Path, required=True, help="the people of the next try")
    command.set_defaults(run=accept)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
