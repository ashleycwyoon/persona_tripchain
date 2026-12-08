#!/usr/bin/env python3
"""Car-only days among generated rollouts.

prepare  Writes the people of a demographics file who can drive and whose household has a car,
         shuffled, in batches of --batch-size (batch_001.jsonl, ...).
select   Reads the final rollouts of the batches generated so far and keeps the people whose day
         is feasible, has at least one trip, and whose every trip was generated and simulated as
         car_driver (no mode fallback). Writes them all, the first --target of them, and a
         summary; exits 0 when the target is reached and 3 when it is not.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

MODE = "car_driver"


def prepare(args) -> None:
    rows = [json.loads(line) for line in args.demographics.read_text().splitlines()]
    eligible = [
        row
        for row in rows
        if row["demographics"].get("can_drive") == "yes"
        and (row["demographics"].get("household", {}).get("cars") or 0) > 0
    ]
    random.Random(args.seed).shuffle(eligible)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(eligible), args.batch_size):
        path = args.output_dir / f"batch_{start // args.batch_size + 1:03d}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in eligible[start : start + args.batch_size]))
    print(f"{len(eligible)} eligible of {len(rows)} people -> {args.output_dir}")


def car_only(rollout: dict) -> bool:
    environment = rollout["decision_trace"]["environment"]
    if not environment.get("feasible"):
        return False
    trips = (environment.get("final_trip_chain") or {}).get("trips") or []
    return bool(trips) and all(
        trip.get("specified_mode") == MODE and trip.get("traveler_mode") == MODE and not trip.get("mode_fallback")
        for trip in trips
    )


def select(args) -> None:
    kept, generated, feasible, not_simulated = [], 0, 0, 0
    for path in sorted(args.rollouts):
        for line in path.read_text().splitlines():
            rollout = json.loads(line)
            generated += 1
            feasible += bool(rollout["decision_trace"]["environment"].get("feasible"))
            if car_only(rollout):
                kept.append(line)
            elif not rollout["decision_trace"]["environment"].get("feasible"):
                modes = (rollout["decision_trace"]["student2"].get("output") or {}).get("trip_modes") or []
                not_simulated += bool(modes) and set(modes) == {MODE}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "car_only_all.jsonl").write_text("".join(line + "\n" for line in kept))
    (args.output_dir / f"car_only_{args.target}.jsonl").write_text("".join(line + "\n" for line in kept[: args.target]))
    summary = {
        "batches": len(args.rollouts),
        "generated_people": generated,
        "feasible_people": feasible,
        "car_only_people": len(kept),
        "car_only_generated_but_infeasible": not_simulated,
        "car_only_share": round(len(kept) / max(1, generated), 4),
        "target": args.target,
        "reached": len(kept) >= args.target,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    sys.exit(0 if summary["reached"] else 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--demographics", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=prepare)
    s = sub.add_parser("select")
    s.add_argument("--rollouts", type=Path, nargs="+", required=True)
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--target", type=int, default=2000)
    s.set_defaults(run=select)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
