#!/usr/bin/env python3
"""Turn rollouts into the Student1 / Student2 training records of GRPO, with their advantages.

Each person has several Student1 outputs ("branches"), and each branch several Student2
samples drawn from the same Student1 output. The rewards are computed here from each
rollout's trace, with the settings in --config:

- Individual rewards (tripchain/rewards.py), minus what the same answer scores on average
  against similar people (tripchain/group_average.py). Student2 returns are centered within a
  branch (one prompt), Student1 returns across a person's branches; a branch's return is the
  mean over its Student2 samples.
- Distribution rewards (tripchain/distribution_reward.py), P/Q - 1, added as they are.
- Each Student's advantages are divided by one std pooled over all of its groups.
- A day that cannot be carried out (tripchain/rewards.py can_be_carried_out) comes first for
  Student2: when only some answers of a branch can, these get +1 and the others -1, whatever
  their rewards; when none can, the branch is left out.

Every value of a Student2 answer is trained with the advantage of its own variable
(tripchain/token_credit.py), the rest of the answer with the whole answer's.

A rollout outside the POI catalog has no realized schedule, so feasibility is not used in
its group. Groups smaller than --min-group-size are skipped and counted.

Writes <output-dir>/student1_updates.jsonl and student2_updates.jsonl for
scripts/train_group_relative.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import load_config, resolve, rows_by_id  # noqa: E402
from tripchain.distribution_reward import (  # noqa: E402
    ACTIVITY_LEVELS,
    DEPARTURE_HOURS,
    LEVELS,
    MODE_LEVELS,
    SCHEDULE_LEVELS,
    WORK_LENGTH_EDGES,
    WORK_START_EDGES,
    bands,
    departure_hour,
    dwell_bands,
    sequence_class,
    sequence_key,
    share_rewards,
    work_bands,
)
from tripchain.group_average import GroupAverage  # noqa: E402
from tripchain.rewards import score_rollout  # noqa: E402
from tripchain.stay_times import with_dwell  # noqa: E402
from tripchain.token_credit import VARIABLES, student2_spans  # noqa: E402

# Rollout status without a realized schedule (a destination outside the POI catalog).
UNJUDGED = "outside_poi_coverage"
# The Student2 variable (tripchain/token_credit.py) whose values each distribution term scores.
TERM_VARIABLE = {
    "trip_mode": "mode",
    "trip_distance": "location",
    "first_departure": "depart",
    "work_arrival": "depart",
    "work_hours": "dwell",
    "activity_dwell": "dwell",
}
STUDENT1_TERM = "sequence"

# person -> Student1 branch -> its rollouts
People = dict[str, dict[str, list[dict]]]


def branch_key(row: dict) -> str:
    """Identifies a Student1 branch: rollouts sharing one Student1 output."""
    return json.dumps(row["decision_trace"]["student1"]["output"], sort_keys=True, ensure_ascii=False)


def read_people(sources: list[str]) -> People:
    people: People = defaultdict(lambda: defaultdict(list))
    for source in sources:
        with Path(source).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row.get("status") in {"ok", "infeasible", UNJUDGED} and row.get("decision_trace"):
                        people[str(row["person_id"])][branch_key(row)].append(row)
    return people


def all_rows(people: People) -> list[dict]:
    return [row for branches in people.values() for rows in branches.values() for row in rows]


def centered(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [value - mean for value in values]


def pooled_advantages(groups: list[list[float]], offsets: list[list[float]]) -> tuple[list[list[float]], float]:
    """Center each group, add the uncentered offsets, then scale all groups by one shared std.

    Returns the advantages and that std."""
    totals = [
        [value + offset for value, offset in zip(centered(values), extra)] for values, extra in zip(groups, offsets)
    ]
    flat = [value for values in totals for value in values]
    scale = (math.sqrt(sum(value * value for value in flat) / len(flat)) if flat else 0.0) or 1.0
    return [[value / scale for value in values] for values in totals], scale


def student1_returns(rows: list[dict], rewards_config: dict) -> list[float]:
    """Student1 returns; without feasibility if any row is unjudged."""
    returns = [row["rewards"]["returns"]["student1"] for row in rows]
    if not any(row.get("status") == UNJUDGED for row in rows):
        return returns
    # Feasibility reaches Student1 two steps discounted.
    weight = float(rewards_config["future_discount"]) ** 2 * float(rewards_config["weights"]["feasibility"])
    return [value - weight * row["rewards"]["components"]["feasibility"] for row, value in zip(rows, returns)]


def split_by_feasibility(groups: list[tuple[str, list[dict]]]) -> tuple[list, list, int]:
    """Student2 groups to compare by reward, groups decided by feasibility, and the number left out."""
    compared, decided, left_out = [], [], 0
    for person, rows in groups:
        passed = [row["rewards"]["can_be_carried_out"] for row in rows]
        if None in passed or all(passed):
            compared.append((person, rows))
        elif any(passed):
            decided.append((person, rows))
        else:
            left_out += 1
    return compared, decided, left_out


def student2_groups(people: People, min_group_size: int) -> list[tuple[str, list[dict]]]:
    """(person, rows) of every branch with enough Student2 answers."""
    return [
        (person, rows) for person, branches in people.items() for rows in branches.values() if len(rows) >= min_group_size
    ]


def variable_parts(rows: list[dict], rewards_config: dict) -> list[dict[str, float]]:
    """Student2's return of each row split by variable, centered in the group, plus its
    distribution parts. The times have distribution rewards only."""
    weights = rewards_config["weights"]
    own = {
        "location": centered([float(weights["location"]) * row["rewards"]["components"]["location"] for row in rows]),
        "mode": centered([float(weights["trip_mode"]) * row["rewards"]["components"]["trip_mode"] for row in rows]),
    }
    return [
        {
            name: (own[name][index] if name in own else 0.0) + row["rewards"]["distribution_parts"][name]
            for name in VARIABLES
        }
        for index, row in enumerate(rows)
    ]


def demographics_by_person(config: dict) -> dict[str, dict]:
    people = rows_by_id(resolve(config["paths"]["test_demographics"]))
    return {person: row.get("demographics", row) for person, row in people.items()}


def add_individual_rewards(rows: list[dict], config: dict, targets: dict[str, dict]) -> None:
    """Compute each row's rewards in place from its own trace."""
    group = GroupAverage(demographics_by_person(config), targets)
    for row in rows:
        environment = row["decision_trace"]["environment"]
        policy = environment.get("policy_output") or {}
        row["rewards"] = score_rollout(policy, targets[str(row["person_id"])], environment, config, group)


def day_items(
    demographics: dict, sequence: list[str], spatial: list[dict], modes: list[str], trip_bands: list
) -> dict[str, list]:
    """The (demographics, value) items of one day for the terms read from the answer itself.

    spatial: one entry per activity, with its dwell_time_min."""

    def at(purpose: str) -> dict:
        return {**demographics, "purpose": purpose}

    dwells = [float(stay.get("dwell_time_min") or 0) for stay in spatial]
    items = {
        "trip_mode": [({**demographics, "distance_band": band}, mode) for mode, band in zip(modes, trip_bands)],
        # A trip's purpose is the activity it arrives at.
        "trip_distance": [(at(str(kind)), band) for kind, band in zip(sequence[1 : len(spatial)], trip_bands)],
        "activity_dwell": [(at(kind), band) for kind, band in dwell_bands(sequence[: len(spatial)], dwells)],
        "first_departure": [],
    }
    if len(sequence) > 1 and spatial:
        # The day starts with its first stay at the day origin, so the length of that stay is the departure.
        leaves = float(spatial[0].get("start_time_min") or 0) + dwells[0]
        items["first_departure"] = [(at(str(sequence[1])), departure_hour(leaves))]
    return items


def work_items(demographics: dict, stays: list[tuple[str, float, float]], origin: float) -> dict[str, list]:
    """The items of the two work terms; none for a day without work or without a schedule."""
    found = work_bands(stays, origin)
    if found is None:
        return {"work_arrival": [], "work_hours": []}
    arrival, hours = found
    return {
        "work_arrival": [({**demographics, "purpose": "work"}, arrival)],
        "work_hours": [({**demographics, "purpose": arrival}, hours)],
    }


def survey_items(target: dict, demographics: dict, trip_bands: list, origin: float) -> dict[str, list]:
    activities = target.get("activities") or []
    stays = [(str(a["activity_type"]), float(a["start_time_min"]), float(a["dwell_time_min"])) for a in activities]
    kinds = [kind for kind, _, _ in stays]
    return {
        **day_items(demographics, kinds, activities, target.get("trip_modes") or [], trip_bands),
        **work_items(demographics, stays, origin),
    }


def generated_items(row: dict, trip_bands: list, origin: float) -> dict[str, list]:
    student1, environment = row["decision_trace"]["student1"], row["decision_trace"]["environment"]
    demographics = student1["input"]["demographics"]
    policy = environment.get("policy_output") or {}
    sequence = policy.get("activity_sequence") or student1["output"]["activity_sequence"]
    spatial = [
        {"dwell_time_min": stay.get("dwell_time_min")}
        for stay in with_dwell(policy.get("location_dwell_by_activity") or [], origin)
    ]
    # Work is read from the realized schedule: a day outside the POI catalog or that could not
    # be routed has none.
    chain = (environment.get("final_trip_chain") or {}).get("activities") or []
    stays = [
        (str(a["activity_type"]), float(a["start_min"]), float(a["end_min"]) - float(a["start_min"])) for a in chain
    ]
    return {
        **day_items(demographics, sequence, spatial, policy.get("trip_modes") or [], trip_bands),
        **work_items(demographics, stays, origin),
    }


def distribution_terms(rows: list[dict], config: dict, targets: dict[str, dict]) -> dict[str, list[float]]:
    """Reward of every distribution term per row, before the weights."""
    # Imported here because it loads pandas and the POI catalog.
    from tripchain.trip_distance import TripDistance

    settings = config["rewards"]["distribution"]
    cap, prior = float(settings["ratio_cap"]), float(settings["prior_strength"])
    origin = float(config["scheduling"]["day_origin_hour"])
    distance = TripDistance.from_config(config)
    people = demographics_by_person(config)
    survey = [(people[person], target) for person, target in targets.items() if person in people]

    # Student1: one sample per branch, whatever its number of Student2 answers.
    surveyed = surveyed_sequences(targets)
    label = lambda sequence: sequence_class(sequence, surveyed, int(settings["sequence_min_count"]))
    branches = {}
    branch_of = [(str(row["person_id"]), branch_key(row)) for row in rows]
    for row, key in zip(rows, branch_of):
        student1 = row["decision_trace"]["student1"]
        branches.setdefault(key, (student1["input"]["demographics"], student1["output"]["activity_sequence"]))
    rewards = share_rewards(
        [[(demo, label(sequence))] for demo, sequence in branches.values()],
        [(demo, label(target.get("activity_sequence") or [])) for demo, target in survey],
        LEVELS,
        prior,
        cap,
    )
    # A sequence nobody was surveyed with has no share of its own, only that of its rare class: 0.
    by_branch = {
        key: reward if surveyed[sequence_key(sequence)] else 0.0
        for (key, (_, sequence)), reward in zip(branches.items(), rewards)
    }
    terms = {STUDENT1_TERM: [by_branch[key] for key in branch_of]}

    truth = [
        survey_items(target, demo, distance.day_bands(target.get("activities") or []), origin)
        for demo, target in survey
    ]
    generated = []
    for row in rows:
        policy = row["decision_trace"]["environment"].get("policy_output") or {}
        trip_bands = distance.day_bands(policy.get("location_dwell_by_activity") or [])
        generated.append(generated_items(row, trip_bands, origin))
    local_prior = float(settings["trip_prior_strength"])
    for name, levels, strength, vocabulary in (
        ("trip_mode", MODE_LEVELS, local_prior, None),
        ("trip_distance", ACTIVITY_LEVELS, local_prior, None),
        ("first_departure", SCHEDULE_LEVELS, prior, {str(hour) for hour in range(DEPARTURE_HOURS)}),
        ("work_arrival", SCHEDULE_LEVELS, prior, bands(WORK_START_EDGES)),
        ("work_hours", SCHEDULE_LEVELS, prior, bands(WORK_LENGTH_EDGES)),
        ("activity_dwell", ACTIVITY_LEVELS, prior, None),
    ):
        terms[name] = share_rewards(
            [items[name] for items in generated],
            [item for items in truth for item in items[name]],
            levels,
            strength,
            cap,
            vocabulary,
        )
    return terms


def surveyed_sequences(targets: dict[str, dict]) -> Counter:
    return Counter(sequence_key(target.get("activity_sequence") or []) for target in targets.values())


def add_distribution_rewards(rows: list[dict], config: dict, targets: dict[str, dict]) -> dict[str, float]:
    """Add the distribution terms to each row's rewards in place; returns their means."""
    weights = config["rewards"]["distribution"]
    terms = distribution_terms(rows, config, targets)
    for index, row in enumerate(rows):
        rewards = row["rewards"]
        rewards["components"].update({f"distribution_{name}": values[index] for name, values in terms.items()})
        # Kept apart from the returns, which are centered per group.
        rewards["distribution_student1"] = float(weights[STUDENT1_TERM]) * terms[STUDENT1_TERM][index]
        parts = dict.fromkeys(VARIABLES, 0.0)
        for name, variable in TERM_VARIABLE.items():
            parts[variable] += float(weights[name]) * terms[name][index]
        rewards["distribution_parts"] = parts
    return {f"distribution_{name}_mean": sum(values) / max(1, len(values)) for name, values in terms.items()}


def update_record(person_id: str, row: dict, student: str, value: float, advantage: float, **extra) -> dict:
    """One training record: the Student's stored prompt and answer with its return and advantage."""
    trace = row["decision_trace"][student]
    if not isinstance(trace.get("input"), dict):
        raise ValueError(
            f"person_id={person_id} rollout_id={row.get('rollout_id')}: "
            f"{student} trace has no stored prompt input; regenerate Student "
            "outputs and rollouts with the current inference code"
        )
    return {
        "person_id": person_id,
        "rollout_id": row.get("rollout_id"),
        "messages": [
            {"role": "user", "content": json.dumps(trace["input"], ensure_ascii=False, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(trace["output"], ensure_ascii=False, separators=(",", ":"))},
        ],
        "return": value,
        "group_advantage": advantage,
        "reward_components": row["rewards"]["components"],
        **extra,
    }


def student2_record(person: str, row: dict, value: float, advantage: float, parts: dict[str, float]) -> dict:
    spans = student2_spans(row["decision_trace"]["student2"]["output"])
    credit = [[start, end, parts[name]] for name in VARIABLES for start, end in spans[name]]
    return update_record(person, row, "student2", value, advantage, token_advantages=credit)


def student2_records(people: People, rewards_config: dict, min_group_size: int) -> Iterator[dict]:
    """One record per Student2 answer, compared with the answers of its branch."""
    compared, decided, _ = split_by_feasibility(student2_groups(people, min_group_size))
    returns = [[row["rewards"]["returns"]["student2"] for row in rows] for _, rows in compared]
    terms = [[sum(row["rewards"]["distribution_parts"].values()) for row in rows] for _, rows in compared]
    advantages, scale = pooled_advantages(returns, terms)
    for (person, rows), values, offsets, group in zip(compared, returns, terms, advantages):
        for row, value, offset, advantage, part in zip(rows, values, offsets, group, variable_parts(rows, rewards_config)):
            yield student2_record(person, row, value + offset, advantage, {name: part[name] / scale for name in part})
    for person, rows in decided:
        for row in rows:
            advantage = 1.0 if row["rewards"]["can_be_carried_out"] else -1.0
            value = row["rewards"]["returns"]["student2"] + sum(row["rewards"]["distribution_parts"].values())
            yield student2_record(person, row, value, advantage, dict.fromkeys(VARIABLES, advantage))


def student1_records(people: People, rewards_config: dict, min_group_size: int) -> Iterator[dict]:
    """One record per branch, compared with the person's other branches."""
    groups = [(person, list(branches.values())) for person, branches in people.items() if len(branches) >= min_group_size]
    returns = []
    for _, branches in groups:
        # Neutralize over all of the person's rollouts, then average per branch.
        values = iter(student1_returns([row for rows in branches for row in rows], rewards_config))
        returns.append([sum(next(values) for _ in rows) / len(rows) for rows in branches])
    terms = [[rows[0]["rewards"]["distribution_student1"] for rows in branches] for _, branches in groups]
    advantages, _ = pooled_advantages(returns, terms)
    for (person, branches), values, offsets, group in zip(groups, returns, terms, advantages):
        for rows, value, offset, advantage in zip(branches, values, offsets, group):
            # Every row in a branch shares the same Student1 prompt and output.
            yield update_record(person, rows[0], "student1", value + offset, advantage, branch_size=len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--config", required=True, help="GRPO train config: reward settings and ground truth")
    args = parser.parse_args()

    people = read_people(args.rollouts)
    rows = all_rows(people)
    config = load_config(args.config)
    targets = rows_by_id(resolve(config["paths"]["ground_truth_reference"]))
    add_individual_rewards(rows, config, targets)
    counts: dict = add_distribution_rewards(rows, config, targets)
    counts["unjudged_rollouts"] = sum(row["status"] == UNJUDGED for row in rows)
    counts["skipped_student1_people"] = sum(len(branches) < args.min_group_size for branches in people.values())
    groups = student2_groups(people, args.min_group_size)
    compared, decided, left_out = split_by_feasibility(groups)
    counts["student2_branches"] = {
        "too_small": sum(len(branches) for branches in people.values()) - len(groups),
        "compared_by_reward": len(compared),
        "decided_by_feasibility": len(decided),
        "left_out_none_feasible": left_out,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("student1", student1_records), ("student2", student2_records)):
        counts[name] = 0
        with (output_dir / f"{name}_updates.jsonl").open("w", encoding="utf-8") as handle:
            for record in records(people, config["rewards"], args.min_group_size):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[name] += 1
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
