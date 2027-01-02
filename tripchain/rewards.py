"""Individual rewards of one rollout and the discounted return of each Student.

Components: Activity (sequence overlap), Location (administrative dong), Dwell, Trip mode
(or the person-level mode ranking), Feasibility and Start time. Location, dwell, trip mode
and start time compare LCS-matched activities. They divide by the longer of the two
sequences, or with `rewards.matched_denominator: true` by the number of matched activities
(trips), so a sequence difference is counted once, by Activity. Nothing matched scores 0.

With a GroupAverage (tripchain/group_average.py), Activity, Location and Trip mode are the
plain score minus what the same answer scores on average against similar people.
"""

from __future__ import annotations

import itertools
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from .stay_times import DAY_ORIGIN_HOUR, with_dwell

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


def activity_reward(predicted: list[str], target: list[str]) -> float:
    """LCS F1 of the predicted and observed activity sequences."""
    if not predicted or not target:
        return 0.0
    return 2.0 * len(lcs_pairs(predicted, target)) / (len(predicted) + len(target))


def meteor_reward(predicted: list[str], target: list[str]) -> float:
    """METEOR (Banerjee & Lavie 2005) of the predicted against the observed activity sequence.

    Activities are matched one to one by type regardless of order (the matching with the
    fewest chunks, which for single-type tokens is the one keeping the longest ordered
    runs). F-mean = 10PR / (R + 9P) is reduced by 0.5 x (chunks / matches)^3, where a chunk
    is a run of matches adjacent and in the same order in both sequences.
    """
    if not predicted or not target:
        return 0.0
    chunks, matches = _fewest_chunks(predicted, target)
    if not matches:
        return 0.0
    precision, recall = matches / len(predicted), matches / len(target)
    f_mean = 10.0 * precision * recall / (recall + 9.0 * precision)
    return f_mean * (1.0 - 0.5 * (chunks / matches) ** 3)


def _fewest_chunks(predicted: list[str], target: list[str]) -> tuple[int, int]:
    """(chunks, matches) of the maximum one-to-one type matching with the fewest chunks."""
    positions: dict[str, list[int]] = {}
    for index, kind in enumerate(target):
        positions.setdefault(kind, []).append(index)
    need: dict[str, int] = {}
    for kind in predicted:
        if kind in positions and need.get(kind, 0) < len(positions[kind]):
            need[kind] = need.get(kind, 0) + 1
    matches = sum(need.values())
    best = [matches + 1]

    def search(index: int, used: frozenset, left: tuple, previous: int, chunks: int) -> None:
        if chunks >= best[0]:
            return
        if index == len(predicted):
            if not any(left):
                best[0] = chunks
            return
        kind = predicted[index]
        slot = kinds.index(kind) if kind in kinds else -1
        if slot >= 0 and left[slot]:
            remaining = left[:slot] + (left[slot] - 1,) + left[slot + 1 :]
            for position in positions[kind]:
                if position not in used:
                    search(index + 1, used | {position}, remaining, position, chunks + (position != previous + 1))
        # Leave this activity unmatched (always, when its type has no match left to give).
        later = sum(1 for other in predicted[index + 1 :] if other == kind)
        if slot < 0 or later >= left[slot]:
            search(index + 1, used, left, -2, chunks)

    kinds = sorted(need)
    search(0, frozenset(), tuple(need[kind] for kind in kinds), -2, 0)
    return best[0], matches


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


ACTIVITY_METRICS = {"lcs_f1": activity_reward, "meteor": meteor_reward}


def first_departure_reward(
    predicted: list[dict[str, Any]], target: list[dict[str, Any]], tolerance_min: float
) -> float:
    """exp(-|first departure - this person's GT first departure| / tolerance).

    The first departure is the end of the first stay (Student2's first dwell). 1 when
    neither day leaves home, 0 when only one of them does.
    """
    def departure(items: list[dict[str, Any]]) -> float | None:
        if len(items) < 2:
            return None
        return float(items[0].get("start_time_min", 0) or 0) + float(items[0].get("dwell_time_min", 0) or 0)

    generated, observed = departure(predicted), departure(target)
    if generated is None or observed is None:
        return float(generated is None and observed is None)
    return math.exp(-abs(generated - observed) / max(1.0, tolerance_min))


def _share(total: float, matched_count: int, longest: int, matched: bool) -> float:
    """total / matched pairs (matched) or / the longer side (default); 0 when there is nothing to divide by."""
    denominator = matched_count if matched else longest
    return total / denominator if denominator > 0 else 0.0


def _location_parts(location: dict[str, Any]) -> tuple[str, str]:
    dong = str(location.get("administrative_dong_name") or location.get("administrative_dong_code") or "").casefold()
    gu = str(location.get("gu") or location.get("sigungu") or "").casefold()
    return dong, gu


def _aligned(
    predicted_sequence: list[str],
    target_sequence: list[str],
    predicted: list[dict[str, Any]],
    target: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(predicted item, target item) for every LCS-matched activity pair."""
    return [
        (predicted[pi], target[ti])
        for pi, ti in lcs_pairs(predicted_sequence, target_sequence)
        if pi < len(predicted) and ti < len(target)
    ]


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
    matched: bool = False,
    exclude_home: bool = False,
    average: Callable[[str, dict[str, Any]], float] | None = None,
) -> float:
    """Score locations on LCS-matched activities; unmatched activities score 0.

    exclude_home: leave the home stays out, whose dong is in the Students' input. A day
    without another activity on either side then scores 1, as a day without trips does in
    trip_mode_reward.
    average: (activity, location) -> the match similar people give it, taken off each match; a
    day without trips then scores 0, as it says nothing about places.
    """
    if not predicted or not target:
        return 0.0
    pairs = lcs_pairs(predicted_sequence, target_sequence)
    lengths = len(predicted), len(target)
    if exclude_home:
        pairs = [(pi, ti) for pi, ti in pairs if predicted_sequence[pi] != "home"]
        lengths = tuple(sum(kind != "home" for kind in days) for days in (predicted_sequence, target_sequence))
        if not any(lengths):
            return 0.0 if average else 1.0
    scores = [
        location_match(predicted[pi].get("location") or {}, target[ti].get("location") or {})
        - (average(predicted_sequence[pi], predicted[pi].get("location") or {}) if average else 0.0)
        for pi, ti in pairs
        if pi < len(predicted) and ti < len(target)
    ]
    return _share(sum(scores), len(scores), max(lengths), matched)


def dwell_reward(
    predicted_sequence: list[str],
    target_sequence: list[str],
    predicted: list[dict[str, Any]],
    target: list[dict[str, Any]],
    tolerance_min: float,
    final_home_residual: bool = False,
    matched: bool = False,
) -> float:
    """Mean exp(-|dwell error| / tolerance) over LCS-matched activities."""
    if final_home_residual:
        # The environment sets the last stay (home or, on a day that ends away
        # from home, any activity) to the rest of the day, so neither side's
        # final dwell is a prediction to score.
        if len(predicted_sequence) > 1:
            predicted_sequence, predicted = predicted_sequence[:-1], predicted[:-1]
        if len(target_sequence) > 1:
            target_sequence, target = target_sequence[:-1], target[:-1]
    if not predicted or not target:
        return 0.0
    errors = [
        abs(float(p.get("dwell_time_min", 0)) - float(t.get("dwell_time_min", 0)))
        for p, t in _aligned(predicted_sequence, target_sequence, predicted, target)
    ]
    # Bounded smooth reward; by default unmatched activities receive zero through the
    # denominator rather than letting a short prediction look artificially good.
    similarities = [math.exp(-error / max(1.0, tolerance_min)) for error in errors]
    return _share(sum(similarities), len(similarities), max(len(predicted), len(target)), matched)


def trip_mode_reward(
    predicted_sequence: list[str],
    target_sequence: list[str],
    predicted_modes: list[str],
    target_modes: list[str],
    matched: bool = False,
    average: Callable[[str, str], float] | None = None,
) -> float:
    """Share of trips whose main mode matches, aligned like the activities.

    Trip i arrives at activity i+1, so a trip is matched through the LCS pair
    of the activities it arrives at; unmatched trips count through the
    denominator, as in the location and dwell rewards.
    average: (activity arrived at, mode) -> its share among similar people, taken off each
    match; a day without trips then scores 0.
    """
    if not predicted_modes and not target_modes:
        return 0.0 if average else 1.0
    if not predicted_modes or not target_modes:
        return 0.0
    hits = [
        (predicted_modes[pi - 1] == target_modes[ti - 1])
        - (average(predicted_sequence[pi], predicted_modes[pi - 1]) if average else 0.0)
        for pi, ti in lcs_pairs(predicted_sequence, target_sequence)
        if 0 < pi <= len(predicted_modes) and 0 < ti <= len(target_modes)
    ]
    return _share(sum(hits), len(hits), max(len(predicted_modes), len(target_modes)), matched)


def mode_preference_reward(
    predicted: list[dict[str, Any]], target: list[dict[str, Any]], persistence: float = 0.8
) -> float:
    """Rank-biased overlap for observed person-level mode rankings."""
    p = [str(item.get("mode")) for item in predicted]
    t = [str(item.get("mode")) for item in target]
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    depth = max(len(p), len(t))
    score = 0.0
    pset: set[str] = set()
    tset: set[str] = set()
    for d in range(1, depth + 1):
        if d <= len(p):
            pset.add(p[d - 1])
        if d <= len(t):
            tset.add(t[d - 1])
        overlap = len(pset & tset) / d
        score += (1.0 - persistence) * (persistence ** (d - 1)) * overlap
    score += persistence**depth * (len(pset & tset) / depth)
    return max(0.0, min(1.0, score))


def _leg_count(environment: dict[str, Any]) -> int:
    """Trips in the evaluated day: the realized trips, else activities minus one."""
    chain = environment.get("final_trip_chain") or {}
    if chain.get("trips"):
        return len(chain["trips"])
    sequence = (environment.get("policy_output") or {}).get("activity_sequence") or []
    return max(0, len(sequence) - 1)


def feasibility_reward(environment: dict[str, Any], config: dict[str, Any], student2: bool = False) -> float:
    """Bonus for a hard-feasible day minus penalties for its constraint violations.

    With `infeasible_penalty`: bonus - infeasible_penalty (infeasible day) - time_per_minute x
    minutes past the day's end - the mode penalty of a feasible day. Without it (earlier
    configs) an infeasible day gets no bonus and loses `route_per_leg` and
    `activity_per_violation` by cause.

    student2: Student2's version, which takes `student2_mode_per_violation` off for every
    trip mode that could not be routed, instead of the share of the day's legs.
    """
    cfg = config["rewards"]["feasibility"]
    if environment.get("status") == "outside_poi_coverage":
        # Not judged: no schedule exists to check. prepare_policy_updates.py
        # leaves realized outcomes out of any group containing such a rollout,
        # so outside-Seoul choices are scored only by the Location reward.
        return 0.0
    violations = environment.get("violations") or {}
    feasible = bool(environment.get("feasible"))
    value = -float(cfg["time_per_minute"]) * float(violations.get("time_min", 0.0))
    if "infeasible_penalty" in cfg:
        value += float(cfg["bonus"])
        if not feasible:
            # No final day to count unroutable modes on: mode_count only says that the
            # search met a car or bicycle constraint, also in modes Student2 did not choose.
            return value - float(cfg["infeasible_penalty"])
    else:
        value += float(cfg["bonus"]) if feasible else 0.0
        value -= float(cfg["route_per_leg"]) * int(violations.get("route_count", 0))
        value -= float(cfg["activity_per_violation"]) * int(violations.get("activity_count", 0))
    mode_count = int(violations.get("mode_count", 0))
    if student2 and "student2_mode_per_violation" in cfg:
        value -= float(cfg["student2_mode_per_violation"]) * mode_count
    elif "mode_share_penalty" in cfg:
        # Share of the day's legs whose Student2 mode could not be routed; unlike a
        # per-leg count it does not penalize long days.
        value -= float(cfg["mode_share_penalty"]) * mode_count / max(1, _leg_count(environment), mode_count)
    else:
        value -= float(cfg["mode_per_violation"]) * mode_count
    return value


def start_time_reward(
    target_sequence: list[str],
    environment: dict[str, Any],
    target: list[dict[str, Any]],
    tolerance_min: float,
    matched: bool = False,
) -> float:
    """Score each realized activity start against this person's own GT start.

    Activities are matched by LCS on the activity sequence, as in the dwell
    reward. The first activity (home at the day origin) starts at 0 on both
    sides, so it is left out. Each matched pair scores
    exp(-|start - GT start| / tolerance); unmatched activities score 0 through
    the denominator. Without a realized schedule (infeasible or outside POI
    coverage) there are no start times to judge, so the score is 0.
    """
    activities = (environment.get("final_trip_chain") or {}).get("activities") or []
    predicted_sequence = [str(item.get("activity_type")) for item in activities][1:]
    predicted, target = activities[1:], target[1:]
    target_sequence = target_sequence[1:]
    if not predicted or not target:
        return 0.0
    similarities = [
        math.exp(-abs(float(p.get("start_min", 0)) - float(t.get("start_time_min", 0))) / max(1.0, tolerance_min))
        for p, t in _aligned(predicted_sequence, target_sequence, predicted, target)
    ]
    return _share(sum(similarities), len(similarities), max(len(predicted), len(target)), matched)


def realized_term(components: dict[str, float], weights: dict[str, Any], student: str) -> float:
    """Weighted feasibility (+ start time) of one rollout, as that Student is scored on it."""
    feasibility = components["feasibility"]
    if student == "student2":
        feasibility = components.get("feasibility_student2", feasibility)
    value = float(weights["feasibility"]) * float(feasibility)
    if "start_time" in components and "start_time" in weights:
        value += float(weights["start_time"]) * float(components["start_time"])
    return value


def score_rollout(
    policy: dict[str, Any],
    target: dict[str, Any],
    environment: dict[str, Any],
    config: dict[str, Any],
    group: GroupAverage | None = None,
) -> dict[str, Any]:
    """Reward components, their weighted total and the discounted return of each Student.

    group: takes the group average off activity, location and trip mode.

    Student2's return is its own local reward (location, dwell, mode, first departure) plus the
    discounted realized outcome (feasibility, start time). Student1's return is
    the activity reward plus Student2's local reward one step discounted and the
    realized outcome two steps discounted.
    """
    predicted_spatial = with_dwell(
        policy.get("location_dwell_by_activity") or [],
        float(config.get("scheduling", {}).get("day_origin_hour", DAY_ORIGIN_HOUR)),
    )
    target_spatial = target.get("activities") or target.get("location_dwell_by_activity") or []
    predicted_sequence = policy.get("activity_sequence") or []
    target_sequence = target.get("activity_sequence") or []
    matched = bool(config["rewards"].get("matched_denominator", False))
    person = str(target.get("person_id"))
    components = {
        # rewards.activity_metric: lcs_f1 (default), meteor or weighted_overlap.
        "activity": weighted_overlap_reward(
            predicted_sequence, target_sequence, [float(a.get("dwell_time_min") or 0) for a in target_spatial]
        )
        if config["rewards"].get("activity_metric") == "weighted_overlap"
        else ACTIVITY_METRICS[config["rewards"].get("activity_metric", "lcs_f1")](predicted_sequence, target_sequence),
        "location": location_reward(
            predicted_sequence,
            target_sequence,
            predicted_spatial,
            target_spatial,
            matched,
            bool(config["rewards"].get("location_excludes_home", False)),
            partial(group.location, person) if group else None,
        ),
        "dwell": dwell_reward(
            predicted_sequence,
            target_sequence,
            predicted_spatial,
            target_spatial,
            float(config["rewards"]["dwell_tolerance_min"]),
            bool(config.get("scheduling", {}).get("final_home_residual", False)),
            matched,
        ),
        "feasibility": feasibility_reward(environment, config),
    }
    if group:
        components["activity"] -= group.activity(person, predicted_sequence)
    weights = config["rewards"]["weights"]
    # Per-trip main modes (weights.trip_mode) replace the person-level ranking.
    mode_component = "trip_mode" if "trip_mode" in weights else "mode_preference"
    if mode_component == "trip_mode":
        components["trip_mode"] = trip_mode_reward(
            predicted_sequence,
            target_sequence,
            policy.get("trip_modes") or [],
            target.get("trip_modes") or [],
            matched,
            partial(group.mode, person) if group else None,
        )
    else:
        components["mode_preference"] = mode_preference_reward(
            policy.get("mode_preference") or [], target.get("mode_preference") or []
        )
    # Per-person start times on the realized schedule (weights.start_time).
    if "start_time" in weights:
        components["start_time"] = start_time_reward(
            target_sequence,
            environment,
            target_spatial,
            float(config["rewards"].get("start_time_tolerance_min", 60.0)),
            matched,
        )
    # This person's first departure, decided by Student2's first dwell (weights.first_departure).
    if "first_departure" in weights:
        components["first_departure"] = first_departure_reward(
            predicted_spatial,
            target_spatial,
            float(config["rewards"].get("first_departure_tolerance_min", 60.0)),
        )
    total = sum(float(weights[name]) * value for name, value in components.items())
    if "student2_mode_per_violation" in config["rewards"]["feasibility"]:
        components["feasibility_student2"] = feasibility_reward(environment, config, student2=True)
    gamma = float(config["rewards"]["future_discount"])
    student2_local = (
        float(weights["location"]) * components["location"]
        + float(weights["dwell"]) * components["dwell"]
        + float(weights[mode_component]) * components[mode_component]
        + float(weights.get("first_departure", 0.0)) * components.get("first_departure", 0.0)
    )
    # Realized-schedule outcomes: produced jointly by both Students and the
    # environment, so both reach the Students one and two steps discounted.
    returns = {
        "student2": student2_local + gamma * realized_term(components, weights, "student2"),
        "student1": float(weights["activity"]) * components["activity"]
        + gamma * student2_local
        + gamma**2 * realized_term(components, weights, "student1"),
    }
    return {"components": components, "weighted_total": total, "returns": returns}
