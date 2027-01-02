#!/usr/bin/env python3
"""Weights of the distribution rewards for a given share of the individual reward.

One rule for both Students: every distribution term gets the same spread, and together they
get the spread that leaves the individual reward --individual-share of the variance of the
advantage. Grouping and centering are those of scripts/prepare_policy_updates.py; the spread
of a term is its RMS over all group members, i.e. its size in the advantage before scaling.

Prints JSON with the weights, and the individual share they give when the parts are added
(the rule takes the two kinds as uncorrelated). --write copies the config with the weights.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_policy_updates as ppu  # noqa: E402
from tripchain.common import load_config, resolve, rows_by_id  # noqa: E402


def rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else 0.0


def share_weights(individual: list[float], terms: dict[str, list[float]], share: float) -> dict:
    """Spreads, weights and resulting individual share of one Student."""
    spreads = {name: rms(values) for name, values in terms.items()}
    together = [sum(terms[name][i] / spreads[name] for name in terms) for i in range(len(individual))]
    size = rms(individual) * math.sqrt((1 - share) / share) / rms(together)
    total = [value + size * other for value, other in zip(individual, together)]
    return {
        "individual_spread": rms(individual),
        "term_spreads": spreads,
        "weights": {name: size / spread for name, spread in spreads.items()},
        "individual_share": (rms(individual) / rms(total)) ** 2,
    }


def write_config(source: str, output: str, weights: dict[str, float]) -> None:
    """Copy the config with the weights of its rewards.distribution block replaced."""
    text = Path(source).read_text(encoding="utf-8")
    start = text.index("\n  distribution:")
    # rewards.weights has a trip_mode of its own, before this block.
    block = text[start:]
    for name, weight in weights.items():
        block, count = re.subn(rf"^    {name}: [0-9.]+$", f"    {name}: {weight:.3f}", block, flags=re.M)
        if count != 1:
            raise SystemExit(f"{source}: expected one rewards.distribution.{name}, found {count}")
    Path(output).write_text(text[:start] + block, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", nargs="+")
    parser.add_argument("--config", required=True)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--individual-share", nargs=2, type=float, metavar=("S1", "S2"), default=(0.5, 0.5))
    parser.add_argument("--write", help="write the config with the new weights to this path")
    args = parser.parse_args()

    people = ppu.read_people(args.rollouts)
    rows = ppu.all_rows(people)
    config = load_config(args.config)
    rewards = config["rewards"]
    targets = rows_by_id(resolve(config["paths"]["ground_truth_reference"]))
    ppu.add_individual_rewards(rows, config, targets)
    ppu.add_distribution_rewards(rows, config, targets)

    term = lambda row, name: row["rewards"]["components"][f"distribution_{name}"]
    individual: dict[str, list[float]] = {"student1": [], "student2": []}
    terms = {"student1": {ppu.STUDENT1_TERM: []}, "student2": {name: [] for name in ppu.TERM_VARIABLE}}
    # Student2 groups that feasibility decides do not use the rewards.
    for _, group in ppu.split_by_feasibility(ppu.student2_groups(people, args.min_group_size))[0]:
        individual["student2"] += ppu.centered([row["rewards"]["returns"]["student2"] for row in group])
        for name, values in terms["student2"].items():
            values += [term(row, name) for row in group]
    for branches in people.values():
        groups = list(branches.values())
        if len(groups) >= args.min_group_size:
            values = iter(ppu.student1_returns([row for group in groups for row in group], rewards))
            individual["student1"] += ppu.centered([sum(next(values) for _ in g) / len(g) for g in groups])
            terms["student1"][ppu.STUDENT1_TERM] += [term(group[0], ppu.STUDENT1_TERM) for group in groups]
    result = {
        student: share_weights(individual[student], terms[student], share)
        for student, share in zip(("student1", "student2"), args.individual_share)
    }
    if args.write:
        write_config(args.config, args.write, {**result["student1"]["weights"], **result["student2"]["weights"]})
    print(json.dumps({"people": len(people), "rollouts": len(rows), **result}, indent=2))


if __name__ == "__main__":
    main()
