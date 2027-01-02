#!/usr/bin/env python3
"""Turn rollouts into the Student1 / Student2 training records of GRPO, with their advantages.

Each person has several Student1 outputs ("branches"), and each branch several Student2
samples drawn from the same Student1 output.

- Student2 returns are centered within a branch (one prompt).
- Student1 returns are centered across a person's branches; a branch's return is the mean
  over its Student2 samples.
- The distribution terms (rewards.distribution, tripchain/distribution_reward.py) are added
  as they are with `form: ratio`, which is 0 for a right share, and centered within the
  demographic cell with `form: log` (default).
- Each Student's advantages are divided by one std pooled over all of its groups.

A rollout outside the POI catalog has no realized schedule, so the feasibility and
start-time terms are dropped from every sample of its group. Groups smaller than
--min-group-size are skipped and counted.

--rescore recomputes the rewards with the current code and --config. Three kinds of extra
rollouts change what is counted and trained on:

  --extra-rollouts      candidates drawn again: scored and trained on, left out of Q
  --reference-rollouts  Student2 answers the policy did not write (the ground truth): in the
                        Student2 group only, left out of Q and of the Student1 return
  --calibration-rollouts  a sample of the policy an earlier round trained: adds the gap it
                        left, log P - log Q of that sample, to every distribution reward;
                        not trained on. Repeat the option for further rounds;
                        --calibration-step adds only a share of the gap
  --policy-rollouts     a sample of the policy during training: moves every distribution
                        reward by log Q_then - log Q_now, not trained on

Writes <output-dir>/student1_updates.jsonl and student2_updates.jsonl for
scripts/train_group_relative.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.common import load_config, resolve, rows_by_id  # noqa: E402
from tripchain.distribution_reward import (  # noqa: E402
    build_departure_rewards,
    activity_count_rewards,
    ACTIVITY_LAYERS,
    DEMOGRAPHIC_LAYERS,
    DISTANCE_LEVELS,
    LEVELS,
    MODE_DISTANCE_LEVELS,
    MODE_DISTANCE_POPULATION,
    WORK_LENGTH_EDGES,
    WORK_START_EDGES,
    activity_dwell_rewards,
    activity_start_rewards,
    build_distribution_rewards,
    cell_values,
    departure_hour,
    distance_band_rewards,
    dwell_bins,
    log_share,
    sequence_class,
    sequence_key,
    share_ratio,
    start_bins,
    work_schedule_bin,
    work_schedule_rewards,
)
from tripchain.group_average import GroupAverage  # noqa: E402
from tripchain.rewards import realized_term, score_rollout  # noqa: E402
from tripchain.stay_times import with_dwell  # noqa: E402
from tripchain.token_credit import VARIABLES, student2_spans  # noqa: E402

# Rollout status without a realized schedule (a destination outside the POI catalog).
UNJUDGED = "outside_poi_coverage"


# Row mark set in main(): False keeps an extra candidate out of Q.
COUNTED = "_counted_in_policy"
REFERENCE = "_reference_answer"


def branch_key(row: dict) -> str:
    """Identifies a Student1 branch: rollouts sharing one Student1 output."""
    return json.dumps(row["decision_trace"]["student1"]["output"], sort_keys=True, ensure_ascii=False)


def centered(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [value - mean for value in values]


def pooled_advantages(
    groups: list[list[float]], offsets: list[list[float]] | None = None
) -> tuple[list[list[float]], float]:
    """Center each group, add the uncentered offsets, then scale all groups by one shared std.

    Returns the advantages and that std."""
    centered_groups = [centered(values) for values in groups]
    if offsets is not None:
        centered_groups = [
            [value + offset for value, offset in zip(values, extra)] for values, extra in zip(centered_groups, offsets)
        ]
    flat = [value for values in centered_groups for value in values]
    scale = (math.sqrt(sum(value * value for value in flat) / len(flat)) if flat else 0.0) or 1.0
    return [[value / scale for value in values] for values in centered_groups], scale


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
        (
            student1 - gamma**2 * realized_term(row["rewards"]["components"], weights, "student1"),
            student2 - gamma * realized_term(row["rewards"]["components"], weights, "student2"),
        )
        for row, (student1, student2) in zip(rows, returns)
    ]


def variable_parts(rows: list[dict], rewards_config: dict) -> list[dict[str, float]]:
    """Student2's return of each row split by variable (tripchain/token_credit.py), centered in
    the group, plus its distribution parts, which are centered per demographic cell already.

    Each variable also gets the realized term, which all of them produce together; as in
    neutral_returns, it is left out of a group that has an unjudged rollout."""
    weights, gamma = rewards_config["weights"], float(rewards_config["future_discount"])
    judged = not any(row.get("status") == UNJUDGED for row in rows)
    mode = "trip_mode" if "trip_mode" in weights else "mode_preference"
    raw = []
    for row in rows:
        components = row["rewards"]["components"]
        own = lambda name: float(weights.get(name, 0.0)) * float(components.get(name, 0.0))
        realized = gamma * realized_term(components, weights, "student2") if judged else 0.0
        raw.append(
            {
                "depart": own("first_departure") + realized,
                "dwell": own("dwell") + realized,
                "location": own("location") + realized,
                "mode": own(mode) + realized,
            }
        )
    means = {name: sum(parts[name] for parts in raw) / len(raw) for name in VARIABLES}
    return [
        {
            name: parts[name] - means[name] + (row["rewards"].get("distribution_parts") or {}).get(name, 0.0)
            for name in VARIABLES
        }
        for row, parts in zip(rows, raw)
    ]


def rescore(rows: list[dict], config: dict, targets: dict[str, dict]) -> None:
    """Recompute stored rewards in place from each rollout's own trace."""
    group = None
    if config["rewards"].get("subtract_group_average"):
        needed = {"activity_metric": "weighted_overlap", "matched_denominator": True, "location_excludes_home": True}
        wrong = [name for name, value in needed.items() if config["rewards"].get(name) != value]
        if wrong:
            raise SystemExit(f"rewards.subtract_group_average needs {needed}; check {wrong}")
        people = rows_by_id(resolve(config["paths"]["test_demographics"]))
        group = GroupAverage({person: row.get("demographics", row) for person, row in people.items()}, targets)
    for row in rows:
        environment = row["decision_trace"]["environment"]
        policy = environment.get("policy_output") or {}
        row["rewards"] = score_rollout(policy, targets[str(row["person_id"])], environment, config, group)


def surveyed_sequences(targets: dict[str, dict]) -> Counter:
    return Counter(sequence_key(target.get("activity_sequence") or []) for target in targets.values())


def is_ratio(settings: dict) -> bool:
    """rewards.distribution.form: ratio (P/Q - 1, not centered) or log (default, centered per cell)."""
    form = settings.get("form", "log")
    if form not in ("log", "ratio"):
        raise SystemExit(f"unknown rewards.distribution.form: {form}")
    return form == "ratio"


def distribution_terms(
    rows: list[dict], config: dict, targets: dict[str, dict], counted: list[bool], population: bool = False
) -> dict[str, list[float]]:
    """Reward of every distribution term per row (0 for a term whose weight is 0).

    counted[i] False: row i is scored but Q is not counted from it. population: every term
    in one group, the whole population, instead of its cells (the activity type, the first
    activity and the distance band stay)."""
    settings = config["rewards"]["distribution"]
    if is_ratio(settings):
        score = share_ratio(float(settings["ratio_cap"]))
    else:
        score = log_share(float(settings.get("clip", 3.0)))
    origin = float(config["scheduling"]["day_origin_hour"])
    sequence_levels = LEVELS[-1:] if population else LEVELS
    mode_levels = MODE_DISTANCE_POPULATION if population else MODE_DISTANCE_LEVELS
    activity_levels = ACTIVITY_LAYERS["population"] if population else DISTANCE_LEVELS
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
    counted_branches = []
    for row, keep in zip(rows, counted):
        key = (str(row["person_id"]), branch_key(row))
        if key not in branch_index:
            student1 = row["decision_trace"]["student1"]
            branch_index[key] = len(branches)
            branches.append((student1["input"]["demographics"], student1["output"]["activity_sequence"]))
            counted_branches.append(keep)
    generated = []
    for row in rows:
        policy = row["decision_trace"]["environment"].get("policy_output") or {}
        item = (row["decision_trace"]["student1"]["input"]["demographics"], policy.get("trip_modes") or [])
        if distance:
            item = (*item, bands.day_bands(policy.get("location_dwell_by_activity") or []))
        generated.append(item)
    min_count = int(settings.get("sequence_min_count", 0))
    surveyed = surveyed_sequences(targets)
    mode_prior = settings.get("trip_mode_prior_strength")
    # Smooth Q by the same number of people as P (tripchain/distribution_reward.py).
    balanced = bool(settings.get("balanced_smoothing", False))
    sequence_rewards, mode_rewards = build_distribution_rewards(
        [(demo, sequence_class(sequence, surveyed, min_count)) for demo, sequence in branches],
        generated,
        [(demo, sequence_class(sequence, surveyed, min_count), *rest) for demo, sequence, *rest in truth],
        float(settings.get("prior_strength", 20.0)),
        score,
        None if mode_prior is None else float(mode_prior),
        balanced,
        counted_branches,
        counted,
        sequence_levels,
        mode_levels,
    )
    count_weight = float(settings.get("activity_count", 0.0))
    count_rewards = [0.0] * len(branches)
    if count_weight:
        count_rewards = activity_count_rewards(
            branches,
            truth,
            float(settings.get("prior_strength", 20.0)),
            score,
            balanced,
            counted_branches,
            sequence_levels,
        )
    layers = ["population"] if population else settings.get("time_layers") or ["cell"]

    def layered(build, chains: dict, *args) -> list[float]:
        """Mean over the layers of one time term."""
        per_layer = [build(*args, levels=chains[layer], counted=counted) for layer in layers]
        return [sum(values) / len(values) for values in zip(*per_layer)]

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
        departure_rewards = layered(
            build_departure_rewards,
            DEMOGRAPHIC_LAYERS,
            [generated_departure(row, origin) for row in rows],
            departure_truth,
            float(settings.get("prior_strength", 20.0)),
            score,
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
            generated_distance,
            distance_truth,
            float(distance_prior),
            score,
            balanced,
            activity_levels,
            counted,
        )

    work_weights = {name: float(settings.get(name, 0.0)) for name in ("work_schedule", "work_arrival", "work_hours")}
    work_terms = {name: [0.0] * len(rows) for name in work_weights}
    if any(work_weights.values()):
        work_truth = []
        for person_id, target in targets.items():
            stays = [
                (str(a["activity_type"]), float(a["start_time_min"]), float(a["dwell_time_min"]))
                for a in target.get("activities") or []
            ]
            value = work_schedule_bin(stays, origin)
            if person_id in people and value:
                work_truth.append((people[person_id].get("demographics", people[person_id]), value))
        generated_work = [generated_work_schedule(row, origin) for row in rows]
        work_prior = float(settings.get("work_schedule_prior_strength", settings.get("prior_strength", 20.0)))
        work_args = (work_prior, score, balanced)
        if work_weights["work_schedule"]:
            work_terms["work_schedule"] = layered(
                work_schedule_rewards, DEMOGRAPHIC_LAYERS, generated_work, work_truth, *work_args
            )

        def split(item, hours: bool):
            """(demographics, context, band): the arrival band, or the work-time band given the arrival."""
            if item is None:
                return None
            arrival, length = item[1].split("_")
            return (item[0], arrival, length) if hours else (item[0], "work", arrival)

        for name, hours, bins in (
            ("work_arrival", False, len(WORK_START_EDGES) + 1),
            ("work_hours", True, len(WORK_LENGTH_EDGES) + 1),
        ):
            if work_weights[name]:
                work_terms[name] = layered(
                    partial(build_departure_rewards, bins=bins),
                    DEMOGRAPHIC_LAYERS,
                    [split(item, hours) for item in generated_work],
                    [split(item, hours) for item in work_truth],
                    *work_args,
                )
    arrival_weight = float(settings.get("activity_start", 0.0))
    arrival_rewards = [0.0] * len(rows)
    if arrival_weight:
        arrival_truth = [
            (
                people[person_id].get("demographics", people[person_id]),
                *start_bins(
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
        generated_arrival = []
        for row in rows:
            chain = (row["decision_trace"]["environment"].get("final_trip_chain") or {}).get("activities") or []
            stays = [(str(a["activity_type"]), float(a["start_min"]), 0.0) for a in chain]
            generated_arrival.append(
                (row["decision_trace"]["student1"]["input"]["demographics"], *start_bins(stays, origin))
            )
        arrival_rewards = activity_start_rewards(
            generated_arrival,
            arrival_truth,
            float(settings.get("activity_start_prior_strength", settings.get("prior_strength", 20.0))),
            score,
            balanced,
            counted,
            activity_levels,
        )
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
            spatial = with_dwell(policy.get("location_dwell_by_activity") or [], origin)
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
        dwell_rewards = layered(
            activity_dwell_rewards,
            ACTIVITY_LAYERS,
            generated_dwell,
            dwell_truth,
            float(settings.get("activity_dwell_prior_strength", settings.get("prior_strength", 20.0))),
            score,
            balanced,
        )
    branch_of = [branch_index[(str(row["person_id"]), branch_key(row))] for row in rows]
    return {
        "sequence": [sequence_rewards[branch] for branch in branch_of],
        "activity_count": [count_rewards[branch] for branch in branch_of],
        "trip_mode": mode_rewards,
        "first_departure": departure_rewards,
        "trip_distance": distance_rewards,
        **work_terms,
        "activity_start": arrival_rewards,
        "activity_dwell": dwell_rewards,
    }


STUDENT2_TERMS = (
    "trip_mode",
    "first_departure",
    "trip_distance",
    "work_schedule",
    "work_arrival",
    "work_hours",
    "activity_start",
    "activity_dwell",
)
# The Student2 variable (tripchain/token_credit.py) whose values each distribution term scores.
TERM_VARIABLE = {
    "trip_mode": "mode",
    "first_departure": "depart",
    "trip_distance": "location",
    "work_schedule": "dwell",
    "work_arrival": "depart",
    "work_hours": "dwell",
    "activity_start": "dwell",
    "activity_dwell": "dwell",
}


def add_distribution_rewards(
    rows: list[dict],
    config: dict,
    targets: dict[str, dict],
    policy_sample: list[dict] | None = None,
    calibration_samples: list[list[dict]] | None = None,
    calibration_step: float = 1.0,
) -> dict:
    """Add the population-level term to each row's returns in place.

    calibration_samples: rollouts of the policies that earlier rounds trained on these rows.
    Every term keeps its value and the gap each sample left, log P - log Q in the whole
    population, is added to it, as calibration constants are in travel models. A share that
    is right adds 0, so the reward that holds it there stays. calibration_step: the share of
    the gap that is added; the shares react strongly, and the whole gap overshot.

    policy_sample: rollouts of the current policy. Every term is then moved by the change
    of the generated share since the rows were made, log Q_then - log Q_now, both counted
    in the whole population: the sample is too small for the cells, where the reward
    keeps its value, but shows a share that training has already corrected or overshot."""
    settings = config["rewards"]["distribution"]
    ratio = is_ratio(settings)
    if ratio and (policy_sample or calibration_samples):
        raise SystemExit("--policy-rollouts and --calibration-rollouts add log shares: they need form: log")
    clip = float(settings.get("clip", 3.0))
    # False: an extra candidate, scored but not a sample of the policy (see the module docstring).
    counted = [bool(row.get(COUNTED, True)) for row in rows]
    terms = distribution_terms(rows, config, targets, counted)
    for sample in calibration_samples or []:
        gap = distribution_terms(
            rows + sample, config, targets, [False] * len(rows) + [True] * len(sample), population=True
        )
        for name, values in terms.items():
            terms[name] = [max(-clip, min(clip, value + calibration_step * left)) for value, left in zip(values, gap[name])]
    if policy_sample:
        then = distribution_terms(rows, config, targets, counted, population=True)
        now = distribution_terms(
            rows + policy_sample, config, targets, [False] * len(rows) + [True] * len(policy_sample), population=True
        )
        for name, values in terms.items():
            terms[name] = [
                max(-clip, min(clip, value + new - old)) for value, new, old in zip(values, now[name], then[name])
            ]

    def cell(row: dict) -> tuple[str, str]:
        values = cell_values(row["decision_trace"]["student1"]["input"]["demographics"])
        return values["occupation"], values["age"]

    if int(settings.get("sequence_min_count", 0)):
        # A sequence nobody was surveyed with would share the reward of its rare class. It gets
        # the mean of its cell instead, i.e. 0 after centering, or 0 when nothing is centered.
        surveyed = surveyed_sequences(targets)
        known = [bool(surveyed[sequence_key(r["decision_trace"]["student1"]["output"]["activity_sequence"])]) for r in rows]
        by_cell: dict[tuple, list[float]] = defaultdict(list)
        for row, value, seen in zip(rows, terms["sequence"], known):
            if seen and not ratio:
                by_cell[cell(row)].append(value)
        means = {key: sum(values) / len(values) for key, values in by_cell.items()}
        terms["sequence"] = [
            value if seen else means.get(cell(row), 0.0) for row, value, seen in zip(rows, terms["sequence"], known)
        ]
    weights = {name: float(settings.get(name, 0.0)) for name in terms}
    for index, row in enumerate(rows):
        for name in terms:
            if weights[name] or name in ("sequence", "trip_mode"):
                row["rewards"]["components"][f"distribution_{name}"] = terms[name][index]
        # Kept apart from the returns so that main() does not center them per person.
        row["rewards"]["distribution_returns"] = {
            "student1": weights["sequence"] * terms["sequence"][index]
            + weights["activity_count"] * terms["activity_count"][index],
            "student2": sum(
                [weights[name] * terms[name][index] for name in STUDENT2_TERMS if weights[name] or name == "trip_mode"]
            ),
        }
        # The same Student2 terms by the variable that decides them (rewards.student2_credit).
        parts = dict.fromkeys(VARIABLES, 0.0)
        for name in STUDENT2_TERMS:
            parts[TERM_VARIABLE[name]] += weights[name] * terms[name][index]
        row["rewards"]["distribution_parts"] = parts

    if not ratio:
        for student in ("student1", "student2"):
            totals: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
            for row in rows:
                total = totals[cell(row)]
                total[0] += row["rewards"]["distribution_returns"][student]
                total[1] += 1.0
            for row in rows:
                total = totals[cell(row)]
                row["rewards"]["distribution_returns"][student] -= total[0] / total[1]
        for variable in VARIABLES:
            sums: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
            for row in rows:
                sums[cell(row)][0] += row["rewards"]["distribution_parts"][variable]
                sums[cell(row)][1] += 1.0
            for row in rows:
                total = sums[cell(row)]
                row["rewards"]["distribution_parts"][variable] -= total[0] / total[1]
    return {
        "distribution_baseline": "none" if ratio else "demographic_cell",
        "distribution_balanced_smoothing": bool(settings.get("balanced_smoothing", False)),
        "distribution_time_layers": settings.get("time_layers") or ["cell"],
        **{f"distribution_{name}_mean": sum(values) / max(1, len(values)) for name, values in terms.items()},
    }


def generated_work_schedule(row: dict, day_origin_hour: float) -> tuple[dict, str] | None:
    """(demographics, work schedule band pair) of one rollout's realized schedule.

    None without work or without a realized schedule (a destination outside the POI
    catalog, or a day that could not be routed)."""
    environment = row["decision_trace"]["environment"]
    chain = (environment.get("final_trip_chain") or {}).get("activities") or []
    value = work_schedule_bin(
        [(str(a["activity_type"]), float(a["start_min"]), float(a["end_min"]) - float(a["start_min"])) for a in chain],
        day_origin_hour,
    )
    return (row["decision_trace"]["student1"]["input"]["demographics"], value) if value else None


def generated_departure(row: dict, day_origin_hour: float) -> tuple[dict, str, str] | None:
    """(demographics, first out-of-home activity, departure hour) of one rollout.

    The day starts at its first stay at the day origin, so Student2's first stay (its first
    dwell, or its departure time) fixes the departure (the realized schedule keeps it unchanged)."""
    student1 = row["decision_trace"]["student1"]
    policy = row["decision_trace"]["environment"].get("policy_output") or {}
    sequence = policy.get("activity_sequence") or student1["output"]["activity_sequence"]
    spatial = with_dwell(policy.get("location_dwell_by_activity") or [], day_origin_hour)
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
    parser.add_argument(
        "--calibration-rollouts",
        nargs="+",
        action="append",
        default=[],
        help="rollouts of the policy an earlier round trained: the gap it left to the survey is added to the "
        "distribution rewards (repeat for each round); they are not trained on",
    )
    parser.add_argument("--calibration-step", type=float, default=1.0, help="share of the gap that is added")
    parser.add_argument(
        "--policy-rollouts",
        nargs="*",
        default=[],
        help="rollouts of the current policy: Q is counted from these alone, and they are not trained on",
    )
    parser.add_argument(
        "--extra-rollouts",
        nargs="*",
        default=[],
        help="candidates drawn again for groups without variety: scored and trained on, left out of Q",
    )
    parser.add_argument(
        "--reference-rollouts",
        nargs="*",
        default=[],
        help="Student2 answers not written by the policy (the ground truth): they join their branch's Student2 "
        "group but not the branch's Student1 return, and are left out of Q",
    )
    args = parser.parse_args()

    def read(sources: list[str]) -> list[dict]:
        rows = []
        for source in sources:
            with Path(source).open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("status") in {"ok", "infeasible", "outside_poi_coverage"} and row.get(
                            "decision_trace"
                        ):
                            rows.append(row)
        return rows

    people: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in read(args.rollouts):
        people[str(row["person_id"])][branch_key(row)].append(row)
    for row in read(args.extra_rollouts):
        row[COUNTED] = False
        people[str(row["person_id"])][branch_key(row)].append(row)
    for row in read(args.reference_rollouts):
        row[COUNTED] = False
        row[REFERENCE] = True
        people[str(row["person_id"])][branch_key(row)].append(row)
    policy_sample = read(args.policy_rollouts)
    calibration_samples = [read(sources) for sources in args.calibration_rollouts]
    if calibration_samples and policy_sample:
        raise SystemExit("--calibration-rollouts adds to the rewards and --policy-rollouts replaces them: use one")
    if any(not sample for sample in calibration_samples):
        raise SystemExit("--calibration-rollouts: no usable rollouts")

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
    if config["rewards"].get("subtract_group_average") and not args.rescore:
        raise SystemExit("rewards.subtract_group_average needs --rescore: stored rewards are plain scores")
    if args.rescore or distribution or any(row.get("status") == UNJUDGED for row in all_rows):
        rewards_config = config["rewards"]
        targets = rows_by_id(resolve(config["paths"]["ground_truth_reference"]))
        if args.rescore:
            rescore(all_rows, config, targets)
        if distribution:
            # After rescoring, which would overwrite the added terms.
            counts.update(
                add_distribution_rewards(
                    all_rows, config, targets, policy_sample, calibration_samples, args.calibration_step
                )
            )
    counts["policy_sample_rollouts"] = len(policy_sample)
    counts["calibration_rollouts"] = [len(sample) for sample in calibration_samples]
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

        # A branch's Student1 return averages the Student2 answers the policy wrote, so every branch
        # is judged by the same Student2 and differs only in its Student1 output.
        branch_rows = [policy for rows in branches.values() if (policy := [r for r in rows if not r.get(REFERENCE)])]
        if len(branch_rows) < args.min_group_size:
            counts["skipped_student1_people"] += 1
            continue
        # Neutralize over all of the person's rollouts, then average per branch.
        flat = [row for rows in branch_rows for row in rows]
        student1_by_row = {id(row): student1 for row, (student1, _) in zip(flat, neutral_returns(flat, rewards_config))}
        means = [sum(student1_by_row[id(row)] for row in rows) / len(rows) for rows in branch_rows]
        # The sequence term is the same for every row of a branch.
        student1_groups.append(
            (person_id, branch_rows, means, [population_term(rows[0], "student1") for rows in branch_rows])
        )

    # rewards.student2_credit: answer (default) trains every token of a Student2 answer with its
    # advantage; per_variable trains each value with its variable's (tripchain/token_credit.py).
    credit = config["rewards"].get("student2_credit", "answer")
    if credit not in ("answer", "per_variable"):
        raise SystemExit(f"unknown rewards.student2_credit: {credit}")
    try:
        student2_advantages, student2_scale = pooled_advantages(
            [returns for _, _, returns, _ in student2_groups], [terms for _, _, _, terms in student2_groups]
        )
        for (person_id, rows, returns, terms), group_advantages in zip(student2_groups, student2_advantages):
            parts = variable_parts(rows, config["rewards"]) if credit == "per_variable" else [None] * len(rows)
            for row, value, term, advantage, part in zip(rows, returns, terms, group_advantages, parts):
                extra = {}
                if part is not None:
                    spans = student2_spans(row["decision_trace"]["student2"]["output"])
                    extra["token_advantages"] = [
                        [start, end, part[name] / student2_scale] for name in VARIABLES for start, end in spans[name]
                    ]
                record = update_record(person_id, row, "student2", value + term, advantage, **extra)
                handles["student2"].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["student2"] += 1

        student1_advantages, _ = pooled_advantages(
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
