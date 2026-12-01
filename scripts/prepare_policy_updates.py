#!/usr/bin/env python3
"""Convert two-level rollout groups into Student1/Student2 credit-assignment records.

Rollouts are sampled hierarchically: each person has several Student1 outputs
("branches"), and each branch has several Student2 samples drawn from the same
Student1 output, i.e. the identical Student2 prompt.

- Student2 returns are centered within one branch, so every compared
  Student2 response answers the same prompt.
- Student1 returns are centered across a person's branches. A branch's
  return is the mean Student1 return over its Student2 samples, so one lucky or
  unlucky Student2 draw does not decide the Student1 credit.

Centered values are then divided by ONE pooled std per Student, taken over all
centered values of that Student's groups, instead of each group's own std.
Groups whose samples nearly tie therefore get small advantages rather than
being blown up to unit scale, while the overall advantage scale stays ~1. This
works for any group size; a zero pooled std falls back to 1.0.

A rollout whose destinations fall outside the POI catalog (status
outside_poi_coverage, e.g. outside Seoul) has no realized schedule, so its
feasibility and start-time components are not judged rather than wrong. Their
stored value is 0, which would rank such a sample below its judged siblings and
teach the Students to avoid outside destinations. In any group containing such
a rollout (the branch for Student2, the person for Student1), the realized
term is removed from every sample's return before centering. Outside-Seoul
choices are then compared only through the Location reward (correct region:
reward, wrong: none), and cannot be used to escape an infeasible schedule
either. Groups without such a rollout keep the full return.

--rescore recomputes every rollout's rewards with the current
tripchain/rewards.py and the --config ground truth, so a reward change can be
applied to existing rollouts without rerunning the environment.

When the --config has rewards.distribution, a population-level term
(tripchain/distribution_reward.py) is added to the returns after rescoring:
Student1 gets `sequence` x log P/Q of its activity sequence, Student2 gets
`trip_mode` x the mean log P/Q of its trip modes, both within the person's
demographic cell. P is the train ground truth (paths.ground_truth_reference,
demographics from paths.test_demographics, which is the train file in GRPO
configs); Q is the policy that generated these rollouts. The mode term is not
passed on to Student1: it is decided by Student2's sampling, not by the
sequence. With `activity_count` set, Student1 also gets that weight x log P/Q of the
number of activities of its sequence, in the same cells. With `first_departure` set, Student2 also gets that weight x log P/Q
of its first departure hour (= its first home dwell), in cells that add the
first out-of-home activity. With `trip_mode_cells: distance` the trip-mode cells
also carry each trip's distance band (prior `trip_mode_prior_strength`). With
`trip_distance` set, Student2 also gets that weight x the mean log P/Q of its trips'
distance bands in trip-purpose x demographic cells (prior
`trip_distance_prior_strength`). With `work_schedule` set, Student2 also gets that weight
x log P/Q of its work day (band of the first arrival at work x band of the total work
time, from the realized schedule) in the demographic cells, and with `activity_dwell`
that weight x the mean log P/Q of the dwell bands of its other activities in activity
type x demographic cells (priors `work_schedule_prior_strength`,
`activity_dwell_prior_strength`). `work_start` scores the first arrival band alone (prior
`work_start_prior_strength`), and `activity_dwell_includes_work: true` puts the work stays
into the activity-dwell term. `activity_start` scores the arrival band of every activity
after the first stay, from the realized schedule, in activity type x demographic cells
(prior `activity_start_prior_strength`), and `activity_end` the departure band of every
activity between the first and the last stay (prior `activity_end_prior_strength`).

The distribution terms are not centered within the person (or branch). Each
sample keeps its own weighted log P/Q, which already compares it with the group
distribution, minus the mean of that term over the person's demographic cell
(occupation x age x gender), and the result is added to the person-centered
individual advantage. The cell mean depends only on the input, so it is a
baseline: it removes the cell's common level (E_Q log P/Q = -KL(Q||P) < 0, which
would push every generated pattern down) and keeps the differences between
patterns. A person whose samples all share one over-represented pattern then
still gets a negative advantage on each of them. (If the terms were part of the
return and centered per person, they would cancel whenever a person's samples
agree: 37% of the v2 train people for Student1.)

This does not silently treat a single sample as GRPO: groups smaller than
--min-group-size are skipped and counted.

Writes <output-dir>/student1_updates.jsonl and student2_updates.jsonl, the
inputs of scripts/train_group_relative.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import load_config, resolve, rows_by_id  # noqa: E402
from tripchain.distribution_reward import (  # noqa: E402
    build_departure_rewards,
    activity_count_rewards,
    activity_dwell_rewards,
    activity_start_rewards,
    build_distribution_rewards,
    cell_values,
    departure_hour,
    distance_band_rewards,
    dwell_bins,
    end_bins,
    start_bins,
    work_schedule_bin,
    work_schedule_rewards,
    work_start_bin,
    work_start_rewards,
)
from tripchain.rewards import score_rollout  # noqa: E402

# Rollout status without a realized schedule (a destination outside the POI catalog).
UNJUDGED = "outside_poi_coverage"


def branch_key(row: dict) -> str:
    """Identifies a Student1 branch: rollouts sharing one Student1 output."""
    return json.dumps(row["decision_trace"]["student1"]["output"], sort_keys=True, ensure_ascii=False)


def centered(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [value - mean for value in values]


def pooled_advantages(groups: list[list[float]], offsets: list[list[float]] | None = None) -> list[list[float]]:
    """Center each group, add the uncentered offsets, then scale all groups by one shared std."""
    centered_groups = [centered(values) for values in groups]
    if offsets is not None:
        centered_groups = [
            [value + offset for value, offset in zip(values, extra)] for values, extra in zip(centered_groups, offsets)
        ]
    flat = [value for values in centered_groups for value in values]
    scale = (math.sqrt(sum(value * value for value in flat) / len(flat)) if flat else 0.0) or 1.0
    return [[value / scale for value in values] for values in centered_groups]


def realized_term(row: dict, weights: dict) -> float:
    """Weighted feasibility (+ start time) of one rollout, as in rewards.score_rollout."""
    components = row["rewards"]["components"]
    value = float(weights["feasibility"]) * float(components["feasibility"])
    if "start_time" in components and "start_time" in weights:
        value += float(weights["start_time"]) * float(components["start_time"])
    return value


def neutral_returns(rows: list[dict], rewards_config: dict | None) -> list[tuple[float, float]]:
    """(student1, student2) returns; without realized terms if any row is unjudged."""
    returns = [
        (float(row["rewards"]["returns"]["student1"]), float(row["rewards"]["returns"]["student2"])) for row in rows
    ]
    if not any(row.get("status") == UNJUDGED for row in rows):
        return returns
    weights, gamma = rewards_config["weights"], float(rewards_config["future_discount"])
    # Realized outcomes reach Student2 once and Student1 twice discounted.
    return [
        (student1 - gamma**2 * realized_term(row, weights), student2 - gamma * realized_term(row, weights))
        for row, (student1, student2) in zip(rows, returns)
    ]


def rescore(rows: list[dict], config: dict, targets: dict[str, dict]) -> None:
    """Recompute stored rewards in place from each rollout's own trace."""
    for row in rows:
        environment = row["decision_trace"]["environment"]
        policy = environment.get("policy_output") or {}
        row["rewards"] = score_rollout(policy, targets[str(row["person_id"])], environment, config)


def add_distribution_rewards(rows: list[dict], config: dict, targets: dict[str, dict]) -> dict:
    """Add the population-level term to each row's returns in place."""
    settings = config["rewards"]["distribution"]
    people = rows_by_id(resolve(config["paths"]["test_demographics"]))
    truth = [
        (
            people[person_id].get("demographics", people[person_id]),
            target.get("activity_sequence") or [],
            target.get("trip_modes") or [],
        )
        for person_id, target in targets.items()
        if person_id in people
    ]
    # trip_mode_cells: distance -> trip-mode cells add the trip's distance band
    # (tripchain/trip_distance.py), from GT dong codes and Student2's own locations.
    distance = settings.get("trip_mode_cells", "demographic") == "distance"
    distance_weight = float(settings.get("trip_distance", 0.0))
    if distance or distance_weight:
        # Imported here because it loads pandas and the POI catalog, which only these options need.
        from tripchain.trip_distance import TripDistance

        bands = TripDistance.from_config(config)
    if distance:
        truth = [
            (*item, bands.day_bands(targets[person_id].get("activities") or []))
            for item, person_id in zip(truth, [pid for pid in targets if pid in people])
        ]
    branch_index: dict[tuple[str, str], int] = {}
    branches = []
    for row in rows:
        key = (str(row["person_id"]), branch_key(row))
        if key not in branch_index:
            student1 = row["decision_trace"]["student1"]
            branch_index[key] = len(branches)
            branches.append((student1["input"]["demographics"], student1["output"]["activity_sequence"]))
    generated = []
    for row in rows:
        policy = row["decision_trace"]["environment"].get("policy_output") or {}
        item = (row["decision_trace"]["student1"]["input"]["demographics"], policy.get("trip_modes") or [])
        if distance:
            item = (*item, bands.day_bands(policy.get("location_dwell_by_activity") or []))
        generated.append(item)
    mode_prior = settings.get("trip_mode_prior_strength")
    # Smooth Q by the same number of people as P (tripchain/distribution_reward.py).
    balanced = bool(settings.get("balanced_smoothing", False))
    sequence_rewards, mode_rewards = build_distribution_rewards(
        branches,
        generated,
        truth,
        float(settings.get("prior_strength", 20.0)),
        float(settings.get("clip", 3.0)),
        None if mode_prior is None else float(mode_prior),
        balanced,
    )
    sequence_weight, mode_weight = float(settings["sequence"]), float(settings["trip_mode"])
    count_weight = float(settings.get("activity_count", 0.0))
    count_rewards = [0.0] * len(branches)
    if count_weight:
        count_rewards = activity_count_rewards(
            branches, truth, float(settings.get("prior_strength", 20.0)), float(settings.get("clip", 3.0)), balanced
        )
    departure_weight = float(settings.get("first_departure", 0.0))
    departure_rewards = [0.0] * len(rows)
    if departure_weight:
        departure_truth = []
        for person_id, target in targets.items():
            activities = target.get("activities") or []
            if person_id in people and len(activities) > 1:
                departure_truth.append(
                    (
                        people[person_id].get("demographics", people[person_id]),
                        str(activities[1]["activity_type"]),
                        departure_hour(
                            float(activities[0].get("start_time_min", 0)) + float(activities[0]["dwell_time_min"])
                        ),
                    )
                )
        departure_rewards = build_departure_rewards(
            [generated_departure(row) for row in rows],
            departure_truth,
            float(settings.get("prior_strength", 20.0)),
            float(settings.get("clip", 3.0)),
            balanced,
        )
    distance_rewards = [0.0] * len(rows)
    if distance_weight:
        # A trip's purpose is the activity it arrives at.
        distance_truth = []
        for person_id, target in targets.items():
            activities = target.get("activities") or []
            if person_id in people and len(activities) > 1:
                distance_truth.append(
                    (
                        people[person_id].get("demographics", people[person_id]),
                        [str(item["activity_type"]) for item in activities[1:]],
                        bands.day_bands(activities),
                    )
                )
        generated_distance = []
        for row in rows:
            student1 = row["decision_trace"]["student1"]
            policy = row["decision_trace"]["environment"].get("policy_output") or {}
            sequence = policy.get("activity_sequence") or student1["output"]["activity_sequence"]
            spatial = policy.get("location_dwell_by_activity") or []
            generated_distance.append(
                (
                    student1["input"]["demographics"],
                    [str(activity) for activity in sequence[1 : len(spatial)]],
                    bands.day_bands(spatial),
                )
            )
        distance_prior = settings.get("trip_distance_prior_strength", settings.get("prior_strength", 20.0))
        distance_rewards = distance_band_rewards(
            generated_distance, distance_truth, float(distance_prior), float(settings.get("clip", 3.0)), balanced
        )
    origin = float(config["scheduling"]["day_origin_hour"])

    def work_term(name: str, to_bin, build) -> list[float]:
        work_truth = []
        for person_id, target in targets.items():
            stays = [
                (str(a["activity_type"]), float(a["start_time_min"]), float(a["dwell_time_min"]))
                for a in target.get("activities") or []
            ]
            value = to_bin(stays, origin)
            if person_id in people and value:
                work_truth.append((people[person_id].get("demographics", people[person_id]), value))
        return build(
            [generated_work_schedule(row, origin, to_bin) for row in rows],
            work_truth,
            float(settings.get(f"{name}_prior_strength", settings.get("prior_strength", 20.0))),
            float(settings.get("clip", 3.0)),
            balanced,
        )

    work_weight = float(settings.get("work_schedule", 0.0))
    work_rewards = [0.0] * len(rows)
    if work_weight:
        work_rewards = work_term("work_schedule", work_schedule_bin, work_schedule_rewards)
    start_weight = float(settings.get("work_start", 0.0))
    start_rewards = [0.0] * len(rows)
    if start_weight:
        start_rewards = work_term("work_start", work_start_bin, work_start_rewards)
    def clock_term(name: str, to_bins) -> list[float]:
        clock_truth = [
            (
                people[person_id].get("demographics", people[person_id]),
                *to_bins(
                    [
                        (str(a["activity_type"]), float(a["start_time_min"]), float(a["dwell_time_min"]))
                        for a in target.get("activities") or []
                    ],
                    origin,
                ),
            )
            for person_id, target in targets.items()
            if person_id in people
        ]
        clock_generated = []
        for row in rows:
            chain = (row["decision_trace"]["environment"].get("final_trip_chain") or {}).get("activities") or []
            stays = [
                (str(a["activity_type"]), float(a["start_min"]), float(a["end_min"]) - float(a["start_min"]))
                for a in chain
            ]
            clock_generated.append((row["decision_trace"]["student1"]["input"]["demographics"], *to_bins(stays, origin)))
        return activity_start_rewards(
            clock_generated,
            clock_truth,
            float(settings.get(f"{name}_prior_strength", settings.get("prior_strength", 20.0))),
            float(settings.get("clip", 3.0)),
            balanced,
        )

    arrival_weight = float(settings.get("activity_start", 0.0))
    arrival_rewards = clock_term("activity_start", start_bins) if arrival_weight else [0.0] * len(rows)
    end_weight = float(settings.get("activity_end", 0.0))
    end_rewards = clock_term("activity_end", end_bins) if end_weight else [0.0] * len(rows)
    dwell_weight = float(settings.get("activity_dwell", 0.0))
    dwell_rewards = [0.0] * len(rows)
    with_work = bool(settings.get("activity_dwell_includes_work", False))
    if dwell_weight:
        dwell_truth = []
        for person_id, target in targets.items():
            activities = target.get("activities") or []
            if person_id in people:
                dwell_truth.append(
                    (
                        people[person_id].get("demographics", people[person_id]),
                        *dwell_bins(
                            [str(a["activity_type"]) for a in activities],
                            [float(a["dwell_time_min"]) for a in activities],
                            with_work,
                        ),
                    )
                )
        generated_dwell = []
        for row in rows:
            student1 = row["decision_trace"]["student1"]
            policy = row["decision_trace"]["environment"].get("policy_output") or {}
            sequence = policy.get("activity_sequence") or student1["output"]["activity_sequence"]
            spatial = policy.get("location_dwell_by_activity") or []
            generated_dwell.append(
                (
                    student1["input"]["demographics"],
                    *dwell_bins(
                        [str(activity) for activity in sequence[: len(spatial)]],
                        [float(item.get("dwell_time_min") or 0) for item in spatial],
                        with_work,
                    ),
                )
            )
        dwell_rewards = activity_dwell_rewards(
            generated_dwell,
            dwell_truth,
            float(settings.get("activity_dwell_prior_strength", settings.get("prior_strength", 20.0))),
            float(settings.get("clip", 3.0)),
            balanced,
        )
    for (
        row,
        mode_reward,
        departure_reward,
        distance_reward,
        work_reward,
        start_reward,
        arrival_reward,
        end_reward,
        dwell_reward,
    ) in zip(
        rows,
        mode_rewards,
        departure_rewards,
        distance_rewards,
        work_rewards,
        start_rewards,
        arrival_rewards,
        end_rewards,
        dwell_rewards,
    ):
        branch = branch_index[(str(row["person_id"]), branch_key(row))]
        sequence_reward = sequence_rewards[branch]
        row["rewards"]["components"]["distribution_sequence"] = sequence_reward
        if count_weight:
            row["rewards"]["components"]["distribution_activity_count"] = count_rewards[branch]
        row["rewards"]["components"]["distribution_trip_mode"] = mode_reward
        student2_terms = [mode_weight * mode_reward]
        if departure_weight:
            row["rewards"]["components"]["distribution_first_departure"] = departure_reward
            student2_terms.append(departure_weight * departure_reward)
        if distance_weight:
            row["rewards"]["components"]["distribution_trip_distance"] = distance_reward
            student2_terms.append(distance_weight * distance_reward)
        if work_weight:
            row["rewards"]["components"]["distribution_work_schedule"] = work_reward
            student2_terms.append(work_weight * work_reward)
        if start_weight:
            row["rewards"]["components"]["distribution_work_start"] = start_reward
            student2_terms.append(start_weight * start_reward)
        if arrival_weight:
            row["rewards"]["components"]["distribution_activity_start"] = arrival_reward
            student2_terms.append(arrival_weight * arrival_reward)
        if end_weight:
            row["rewards"]["components"]["distribution_activity_end"] = end_reward
            student2_terms.append(end_weight * end_reward)
        if dwell_weight:
            row["rewards"]["components"]["distribution_activity_dwell"] = dwell_reward
            student2_terms.append(dwell_weight * dwell_reward)
        # Kept apart from the returns so that main() does not center them per person.
        row["rewards"]["distribution_returns"] = {
            "student1": sequence_weight * sequence_reward + count_weight * count_rewards[branch],
            "student2": sum(student2_terms),
        }

    def cell(row: dict) -> tuple[str, str, str]:
        values = cell_values(row["decision_trace"]["student1"]["input"]["demographics"])
        return values["occupation"], values["age"], values["gender"]

    for student in ("student1", "student2"):
        totals: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for row in rows:
            total = totals[cell(row)]
            total[0] += row["rewards"]["distribution_returns"][student]
            total[1] += 1.0
        for row in rows:
            total = totals[cell(row)]
            row["rewards"]["distribution_returns"][student] -= total[0] / total[1]
    return {
        "distribution_baseline": "demographic_cell",
        "distribution_balanced_smoothing": balanced,
        "distribution_truth_people": len(truth),
        "distribution_branches": len(branches),
        "distribution_sequence_mean": sum(sequence_rewards) / max(1, len(sequence_rewards)),
        "distribution_activity_count_mean": sum(count_rewards) / max(1, len(count_rewards)),
        "distribution_trip_mode_mean": sum(mode_rewards) / max(1, len(mode_rewards)),
        "distribution_first_departure_mean": sum(departure_rewards) / max(1, len(departure_rewards)),
        "distribution_trip_distance_mean": sum(distance_rewards) / max(1, len(distance_rewards)),
        "distribution_work_schedule_mean": sum(work_rewards) / max(1, len(work_rewards)),
        "distribution_work_start_mean": sum(start_rewards) / max(1, len(start_rewards)),
        "distribution_activity_start_mean": sum(arrival_rewards) / max(1, len(arrival_rewards)),
        "distribution_activity_end_mean": sum(end_rewards) / max(1, len(end_rewards)),
        "distribution_activity_dwell_mean": sum(dwell_rewards) / max(1, len(dwell_rewards)),
    }


def generated_work_schedule(row: dict, day_origin_hour: float, to_bin=work_schedule_bin) -> tuple[dict, str] | None:
    """(demographics, work schedule band pair or to_bin value) of one rollout's realized schedule.

    None without work or without a realized schedule (a destination outside the POI
    catalog, or a day that could not be routed)."""
    environment = row["decision_trace"]["environment"]
    chain = (environment.get("final_trip_chain") or {}).get("activities") or []
    value = to_bin(
        [(str(a["activity_type"]), float(a["start_min"]), float(a["end_min"]) - float(a["start_min"])) for a in chain],
        day_origin_hour,
    )
    return (row["decision_trace"]["student1"]["input"]["demographics"], value) if value else None


def generated_departure(row: dict) -> tuple[dict, str, str] | None:
    """(demographics, first out-of-home activity, departure hour) of one rollout.

    The day starts at home at the day origin, so Student2's first home dwell is
    the departure time (the realized schedule keeps it unchanged)."""
    student1 = row["decision_trace"]["student1"]
    policy = row["decision_trace"]["environment"].get("policy_output") or {}
    sequence = policy.get("activity_sequence") or student1["output"]["activity_sequence"]
    spatial = policy.get("location_dwell_by_activity") or []
    if len(sequence) < 2 or not spatial:
        return None
    return (
        student1["input"]["demographics"],
        str(sequence[1]),
        departure_hour(float(spatial[0].get("dwell_time_min", 0))),
    )


def population_term(row: dict, student: str) -> float:
    """Distribution term of one rollout, not centered per person (0 without rewards.distribution)."""
    return float((row["rewards"].get("distribution_returns") or {}).get(student, 0.0))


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument(
        "--config",
        required=True,
        help="GRPO train config: reward weights, discount, distribution term and ground truth",
    )
    parser.add_argument(
        "--rescore", action="store_true", help="recompute rewards with the current reward code before grouping"
    )
    args = parser.parse_args()
    people: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for source in args.rollouts:
        with Path(source).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row.get("status") in {"ok", "infeasible", "outside_poi_coverage"} and row.get("decision_trace"):
                        people[str(row["person_id"])][branch_key(row)].append(row)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        name: (output_dir / f"{name}_updates.jsonl").open("w", encoding="utf-8") for name in ("student1", "student2")
    }
    counts = {"student1": 0, "student2": 0, "skipped_student1_people": 0, "skipped_student2_branches": 0}
    # Groups are collected first because the pooled std needs every group.
    all_rows = [row for branches in people.values() for rows in branches.values() for row in rows]
    rewards_config = None
    config = load_config(args.config)
    distribution = "distribution" in config["rewards"]
    if args.rescore or distribution or any(row.get("status") == UNJUDGED for row in all_rows):
        rewards_config = config["rewards"]
        targets = rows_by_id(resolve(config["paths"]["ground_truth_reference"]))
        if args.rescore:
            rescore(all_rows, config, targets)
        if distribution:
            # After rescoring, which would overwrite the added terms.
            counts.update(add_distribution_rewards(all_rows, config, targets))
    counts["unjudged_rollouts"] = sum(
        row.get("status") == UNJUDGED for branches in people.values() for rows in branches.values() for row in rows
    )
    student2_groups: list[tuple[str, list[dict], list[float], list[float]]] = []
    student1_groups: list[tuple[str, list[list[dict]], list[float], list[float]]] = []
    for person_id, branches in people.items():
        for rows in branches.values():
            if len(rows) < args.min_group_size:
                counts["skipped_student2_branches"] += 1
                continue
            returns = [student2 for _, student2 in neutral_returns(rows, rewards_config)]
            student2_groups.append((person_id, rows, returns, [population_term(row, "student2") for row in rows]))

        if len(branches) < args.min_group_size:
            counts["skipped_student1_people"] += 1
            continue
        branch_rows = list(branches.values())
        # Neutralize over all of the person's rollouts, then average per branch.
        flat = [row for rows in branch_rows for row in rows]
        student1_by_row = {id(row): student1 for row, (student1, _) in zip(flat, neutral_returns(flat, rewards_config))}
        means = [sum(student1_by_row[id(row)] for row in rows) / len(rows) for rows in branch_rows]
        # The sequence term is the same for every row of a branch.
        student1_groups.append(
            (person_id, branch_rows, means, [population_term(rows[0], "student1") for rows in branch_rows])
        )

    try:
        student2_advantages = pooled_advantages(
            [returns for _, _, returns, _ in student2_groups], [terms for _, _, _, terms in student2_groups]
        )
        for (person_id, rows, returns, terms), group_advantages in zip(student2_groups, student2_advantages):
            for row, value, term, advantage in zip(rows, returns, terms, group_advantages):
                record = update_record(person_id, row, "student2", value + term, advantage)
                handles["student2"].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["student2"] += 1

        student1_advantages = pooled_advantages(
            [means for _, _, means, _ in student1_groups], [terms for _, _, _, terms in student1_groups]
        )
        for (person_id, branch_rows, means, terms), group_advantages in zip(student1_groups, student1_advantages):
            for rows, value, term, advantage in zip(branch_rows, means, terms, group_advantages):
                # Every row in a branch shares the same Student1 prompt and output.
                record = update_record(person_id, rows[0], "student1", value + term, advantage, branch_size=len(rows))
                handles["student1"].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["student1"] += 1
    finally:
        for handle in handles.values():
            handle.close()
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
