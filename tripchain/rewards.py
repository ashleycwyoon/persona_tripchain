"""Individual rewards of one rollout and the return of each Student.

- Activity: overlap of the activity sequence with the person's own day (weighted_overlap_reward).
- Location and Trip mode: mean match over the LCS-matched activities (trips), so a sequence
  difference is counted once, by Activity. Home stays are left out of the location, as the home
  dong is in the input.
  A very long walk takes a fixed amount off the trip mode.
- Feasibility: what the environment made of the day, a score for Student1. For Student2 it is a
  condition instead (can_be_carried_out), applied in scripts/prepare_policy_updates.py.

With a GroupAverage (tripchain/group_average.py), as in training, Activity, Location and Trip
mode are that score minus what the same answer scores on average against similar people.
"""

from __future__ import annotations

import itertools
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .group_average import GroupAverage


def lcs_pairs(left: list[str], right: list[str]) -> list[tuple[int, int]]:
    """Index pairs of one longest common activity subsequence.

    Shared by the dense rewards and scripts/evaluate_population.py so training
    and reporting align predicted and observed activities the same way.
    """
    n, m = len(left), len(right)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = 1 + dp[i + 1][j + 1] if left[i] == right[j] else max(dp[i + 1][j], dp[i][j + 1])
    pairs = []
    i = j = 0
    while i < n and j < m:
        if left[i] == right[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


# Median dwell (min) per activity type between the first and the last stay, train ground truth
# (v3, 2026-12-05). Weights an activity the target does not have.
TYPICAL_DWELL_MIN = {
    "work": 370.0,
    "school": 260.0,
    "home": 85.0,
    "leisure": 80.0,
    "eat_out": 60.0,
    "medical": 50.0,
    "other": 30.0,
    "shopping": 20.0,
    "escort_care": 5.0,
}
MIN_ACTIVITY_WEIGHT = 0.3
# Taken off the activity score for every matched activity out of the target order.
ORDER_PENALTY = 0.1
# Pairings of repeated activities tried per type and per day; real days stay far below.
MAX_PAIRINGS_PER_TYPE = 1000
MAX_PAIRINGS = 20000


def activity_weight(activity: str, dwell_min: float) -> float:
    """sqrt(log(1 + dwell / 60 min)), at least MIN_ACTIVITY_WEIGHT; home is 1 (its first and last
    stays hold the night)."""
    if activity == "home":
        return 1.0
    return max(MIN_ACTIVITY_WEIGHT, math.sqrt(math.log1p(max(0.0, float(dwell_min)) / 60.0)))


def weighted_overlap_reward(predicted: list[str], target: list[str], target_dwell_min: list[float]) -> float:
    """Activity overlap weighted by the target's own dwell, minus ORDER_PENALTY per misplaced activity.

    score = 2 x matched weight / (predicted weight + target weight) - ORDER_PENALTY x misplaced,
    at least 0. Activities are matched one to one by type, whatever their order. When one day
    has more of a type, the pairing with the highest score counts, so a day that only leaves out
    one of two care stops is not also scored as out of order. A matched activity weighs what its
    target stay weighs, an unmatched predicted one what its type typically weighs
    (TYPICAL_DWELL_MIN). `misplaced` is the number of matched activities that would have to move
    to put all of them in the target order.
    Target home-work 9 h-leisure 1 h-home: same 1.00, swapped 0.90, no leisure 0.89, no work 0.79.
    """
    if not predicted or not target:
        return 0.0
    target_weights = [activity_weight(a, d) for a, d in zip(target, target_dwell_min)]
    unmatched = 0.0
    choices = []  # per type: every way to pair its activities in day order
    for kind in sorted(set(predicted)):
        ours = [i for i, activity in enumerate(predicted) if activity == kind]
        theirs = [i for i, activity in enumerate(target) if activity == kind]
        count = min(len(ours), len(theirs))
        unmatched += (len(ours) - count) * activity_weight(kind, TYPICAL_DWELL_MIN.get(kind, 60.0))
        if not count:
            continue
        ours_kept: Any = itertools.combinations(ours, count)
        theirs_kept: Any = itertools.combinations(theirs, count)
        if math.comb(len(ours), count) * math.comb(len(theirs), count) > MAX_PAIRINGS_PER_TYPE:
            # A degenerate day with a type repeated many times: its first and longest stays.
            ours_kept = [ours[:count]]
            theirs_kept = [sorted(sorted(theirs, key=lambda i: -target_weights[i])[:count])]
        choices.append([list(zip(a, b)) for a, b in itertools.product(ours_kept, theirs_kept)])
    if not choices:
        return 0.0
    if math.prod(len(options) for options in choices) > MAX_PAIRINGS:
        choices = [options[:1] for options in choices]
    best = 0.0
    for pairing in itertools.product(*choices):
        pairs = sorted(pair for pairs_of_kind in pairing for pair in pairs_of_kind)
        matched = sum(target_weights[index] for _, index in pairs)
        overlap = 2.0 * matched / (matched + unmatched + sum(target_weights))
        # Longest run of matches whose target positions increase; the others are misplaced.
        longest: list[int] = []
        for i, (_, index) in enumerate(pairs):
            longest.append(1 + max((longest[j] for j in range(i) if pairs[j][1] < index), default=0))
        best = max(best, overlap - ORDER_PENALTY * (len(pairs) - max(longest)))
    return best


def _location_parts(location: dict[str, Any]) -> tuple[str, str]:
    dong = str(location.get("administrative_dong_name") or location.get("administrative_dong_code") or "").casefold()
    gu = str(location.get("gu") or location.get("sigungu") or "").casefold()
    return dong, gu


def is_external(location: dict[str, Any]) -> bool:
    """Outside Seoul: a Student2 'external' choice, or an observed non-Seoul sido."""
    if location.get("scope"):
        return location["scope"] == "external"
    return str(location.get("sido") or "Seoul").casefold() != "seoul"


def location_match(predicted: dict[str, Any], target: dict[str, Any]) -> float:
    """1 at the finest level Student2 can name, 0.5 one level up, 0 otherwise.

    Inside Seoul the finest level is the administrative dong (then gu). Outside
    Seoul Student2 can only name sido/sigungu, so sigungu is the finest level
    (then sido). Choosing Seoul for an outside destination, or the reverse,
    scores 0, so "outside Seoul" is scored like any other choice.
    """
    if is_external(predicted) != is_external(target):
        return 0.0
    pdong, pgu = _location_parts(predicted)
    tdong, tgu = _location_parts(target)
    if is_external(predicted):
        psido = str(predicted.get("sido") or "").casefold()
        tsido = str(target.get("sido") or "").casefold()
        if pgu and pgu == tgu:
            return 1.0
        return 0.5 if psido and psido == tsido else 0.0
    if pdong and pdong == tdong and pgu == tgu:
        return 1.0
    return 0.5 if pgu and pgu == tgu else 0.0


def location_reward(
    predicted_sequence: list[str],
    target_sequence: list[str],
    predicted: list[dict[str, Any]],
    target: list[dict[str, Any]],
    average: Callable[[str, dict[str, Any]], float] | None = None,
) -> float:
    """Mean location_match over the LCS-matched activities other than home; 0 without any.

    average: (activity, location) -> the match similar people give it, taken off each match."""
    scores = [
        location_match(predicted[pi].get("location") or {}, target[ti].get("location") or {})
        - (average(predicted_sequence[pi], predicted[pi].get("location") or {}) if average else 0.0)
        for pi, ti in lcs_pairs(predicted_sequence, target_sequence)
        if predicted_sequence[pi] != "home" and pi < len(predicted) and ti < len(target)
    ]
    return sum(scores) / len(scores) if scores else 0.0


def trip_mode_reward(
    predicted_sequence: list[str],
    target_sequence: list[str],
    predicted_modes: list[str],
    target_modes: list[str],
    average: Callable[[str, str], float] | None = None,
) -> float:
    """Share of the matched trips whose main mode is the surveyed one; 0 without any.

    Trip i arrives at activity i+1, so a trip is matched through the LCS pair of the
    activities it arrives at.
    average: (activity arrived at, mode) -> its share among similar people, taken off each match."""
    hits = [
        (predicted_modes[pi - 1] == target_modes[ti - 1])
        - (average(predicted_sequence[pi], predicted_modes[pi - 1]) if average else 0.0)
        for pi, ti in lcs_pairs(predicted_sequence, target_sequence)
        if 0 < pi <= len(predicted_modes) and 0 < ti <= len(target_modes)
    ]
    return sum(hits) / len(hits) if hits else 0.0


def _leg_count(environment: dict[str, Any]) -> int:
    """Trips in the evaluated day: the realized trips, else activities minus one."""
    chain = environment.get("final_trip_chain") or {}
    if chain.get("trips"):
        return len(chain["trips"])
    sequence = (environment.get("policy_output") or {}).get("activity_sequence") or []
    return max(0, len(sequence) - 1)


# Failure reason of a home dong that has no home in the building catalog (tripchain/poi.py).
NO_HOME = "NO_HOME_POI"


def can_be_carried_out(environment: dict[str, Any]) -> bool | None:
    """Whether the day ends in time and every trip can be made in its mode; None if not judged:
    a stay outside Seoul, or a home dong without a home in the building catalog, which no
    answer can change.

    A mode that cannot be used at all (driving without a licence or where the car is not, no
    route) fails the day. A very long walk does not: it is possible."""
    if environment.get("status") == "outside_poi_coverage" or NO_HOME in str(environment.get("failure_reason")):
        return None
    return bool(environment.get("feasible")) and not int((environment.get("violations") or {}).get("mode_count", 0))


def long_walk_penalty(environment: dict[str, Any], config: dict[str, Any]) -> float:
    limit = config["rewards"]["long_walk"]
    trips = (environment.get("final_trip_chain") or {}).get("trips") or []
    walks = sum(
        trip.get("traveler_mode") == "walk" and float(trip["travel_time_min"]) > float(limit["max_minutes"])
        for trip in trips
    )
    return float(limit["penalty"]) * walks


def feasibility_reward(environment: dict[str, Any], config: dict[str, Any]) -> float:
    """Student1's score of what the environment made of the day (rewards.feasibility)."""
    if environment.get("status") == "outside_poi_coverage":
        # Not judged: no schedule exists to check. prepare_policy_updates.py leaves feasibility
        # out of any group containing such a rollout.
        return 0.0
    cfg = config["rewards"]["feasibility"]
    violations = environment.get("violations") or {}
    value = float(cfg["bonus"]) - float(cfg["time_per_minute"]) * float(violations.get("time_min", 0.0))
    if not environment.get("feasible"):
        # No final day to count impossible modes on: mode_count only says that the search met a
        # car constraint, also in modes Student2 did not choose.
        return value - float(cfg["infeasible_penalty"])
    mode_count = int(violations.get("mode_count", 0))
    return value - float(cfg["mode_share_penalty"]) * mode_count / max(1, _leg_count(environment), mode_count)


def score_rollout(
    policy: dict[str, Any],
    target: dict[str, Any],
    environment: dict[str, Any],
    config: dict[str, Any],
    group: GroupAverage | None = None,
) -> dict[str, Any]:
    """Reward components, their weighted total and the discounted return of each Student.

    group: takes the group average off activity, location and trip mode.

    Student2's return is its own reward (location, mode). Student1's return is the activity reward plus Student2's reward
    one step discounted and the feasibility two steps discounted.
    """
    predicted_spatial = policy.get("location_dwell_by_activity") or []
    target_spatial = target.get("activities") or target.get("location_dwell_by_activity") or []
    predicted_sequence = policy.get("activity_sequence") or []
    target_sequence = target.get("activity_sequence") or []
    person = str(target.get("person_id"))
    components = {
        "activity": weighted_overlap_reward(
            predicted_sequence, target_sequence, [float(a.get("dwell_time_min") or 0) for a in target_spatial]
        )
        - (group.activity(person, predicted_sequence) if group else 0.0),
        "location": location_reward(
            predicted_sequence,
            target_sequence,
            predicted_spatial,
            target_spatial,
            partial(group.location, person) if group else None,
        ),
        "trip_mode": trip_mode_reward(
            predicted_sequence,
            target_sequence,
            policy.get("trip_modes") or [],
            target.get("trip_modes") or [],
            partial(group.mode, person) if group else None,
        )
        - long_walk_penalty(environment, config),
        "feasibility": feasibility_reward(environment, config),
    }
    weights = {name: float(value) for name, value in config["rewards"]["weights"].items()}
    total = sum(weights[name] * value for name, value in components.items())
    gamma = float(config["rewards"]["future_discount"])
    student2_local = sum(weights[name] * components[name] for name in ("location", "trip_mode"))
    returns = {
        "student2": student2_local,
        "student1": weights["activity"] * components["activity"]
        + gamma * student2_local
        + gamma**2 * weights["feasibility"] * components["feasibility"],
    }
    return {
        "components": components,
        "weighted_total": total,
        "returns": returns,
        "can_be_carried_out": can_be_carried_out(environment),
    }
