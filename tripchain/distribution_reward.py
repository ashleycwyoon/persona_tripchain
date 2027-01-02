"""Distribution reward: does a group of similar people get the surveyed spread of answers?

    r(x) = min(P_cell(x) / Q_cell(x), cap) - 1

P is the share of x in the train ground truth, Q the share the policy generates, both within
a cell of similar people. Answers generated too often are penalized, too rarely rewarded. A
share that is right scores 0 and the reward averages 0 over Q, so it needs no baseline
(GDC++, Korbak et al. 2022).

- Small cells are smoothed towards their parent (e.g. occupation x age ->
  occupation -> everyone); the root has an add-epsilon floor.
- Q is counted from the rollouts being scored, without the sample itself (leave-one-out),
  and smoothed by the same number of people as P.

Terms (scripts/prepare_policy_updates.py), weighted in rewards.distribution:

  Student1  sequence         activity sequence; the ones surveyed less often than
                             sequence_min_count are counted by class (sequence_class)
  Student2  trip_mode        mode of each trip, in cells of its distance band
            trip_distance    distance band of each trip, in cells of its purpose
            first_departure  hour of leaving home, in cells of the first activity
            work_arrival     first arrival at work
            work_hours       total work time, in cells of the arrival band
            activity_dwell   dwell band of each activity but work, in cells of its type
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

from .population_metrics import MAX_COUNT, age_bucket

# One value of one person: (demographics, value). A trip or a stay adds what its cell needs
# to the demographics: "distance_band" or "purpose".
Item = tuple[dict[str, Any], str]

# Finest cell first; each level is backed off to the next one. The levels of one distribution
# have distinct lengths, so their keys never collide.
# Gender is left out except for the mode: its cells were small, and the sign of a reward then
# depended on which half of the survey it was counted from (first departure: 18% -> 9%).
LEVELS = (("occupation", "age"), ("occupation",), ())
MODE_LEVELS = (
    ("distance_band", "occupation", "age", "gender"),
    ("distance_band", "age", "gender"),
    ("distance_band", "age"),
    ("distance_band",),
    (),
)
# Trip distance and dwell.
ACTIVITY_LEVELS = (("purpose", "occupation", "age"), ("purpose", "age"), ("purpose",), ())
# First departure, work arrival and work time.
SCHEDULE_LEVELS = (("purpose", "occupation", "age"), ("purpose", "occupation"), ("purpose",), ())


def cell_keys(demographics: dict[str, Any], levels: tuple = LEVELS) -> list[tuple[str, ...]]:
    """The person's cell at every level, finest first."""
    values = {
        "occupation": str(demographics.get("occupation", "unknown")),
        "age": age_bucket(demographics.get("age", 0)),
        "gender": str(demographics.get("gender", "unknown")),
        "distance_band": str(demographics.get("distance_band", "")),
        "purpose": str(demographics.get("purpose", "")),
    }
    return [tuple(values[name] for name in level) for level in levels]


class CellDistribution:
    """Hierarchically smoothed categorical distribution per demographic cell."""

    def __init__(
        self, items: Iterable[Item], vocabulary: set[str], prior_strength: float, levels: tuple, scale: float = 1.0
    ):
        """prior_strength: number of items of the parent cell mixed into every cell.
        scale: factor on the smoothing, for a sample of another size than the survey."""
        self.levels = levels
        # Keys of different levels differ in length, so one dict holds all levels.
        self.counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for demographics, value in items:
            for key in cell_keys(demographics, levels):
                self.counts[key][value] += 1
        self.vocabulary_size = max(1, len(vocabulary))
        self.prior_strength = float(prior_strength) * scale
        self.root_epsilon = 0.5 * scale

    def prob(
        self, demographics: dict[str, Any], value: str, exclude: dict[tuple[str, ...], Counter] | None = None
    ) -> float:
        """exclude: counts to leave out, by cell (own_counts of one sample)."""
        empty = Counter()

        def counts(key):
            cell = self.counts.get(key) or empty
            own = (exclude or {}).get(key, empty)
            return cell[value] - own[value], sum(cell.values()) - sum(own.values())

        keys = cell_keys(demographics, self.levels)
        hit, total = counts(keys[-1])
        probability = (hit + self.root_epsilon) / (total + self.root_epsilon * self.vocabulary_size)
        for key in reversed(keys[:-1]):
            hit, total = counts(key)
            if total <= 0:
                continue
            probability = (hit + self.prior_strength * probability) / (total + self.prior_strength)
        return probability

    def own_counts(self, items: Iterable[Item]) -> dict[tuple[str, ...], Counter]:
        """Per-cell value counts of one sample's items, for leave-one-out."""
        own: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for demographics, value in items:
            for key in cell_keys(demographics, self.levels):
                own[key][value] += 1
        return own


def share_ratio(p: float, q: float, cap: float) -> float:
    """cap: the largest P / Q that counts, for values that are hardly ever generated."""
    return min(p / q, cap) - 1.0


def share_rewards(
    samples: list[list[Item]],
    truth: list[Item],
    levels: tuple,
    prior_strength: float,
    cap: float,
    vocabulary: set[str] | None = None,
) -> list[float]:
    """Mean share_ratio over the items of each generated sample; 0 for a sample without items.

    samples: the items of each generated answer. truth: the items of the whole survey.
    vocabulary: the possible values (default: those of the survey and the samples)."""
    generated = [item for own in samples for item in own]
    if vocabulary is None:
        vocabulary = {value for _, value in truth} | {value for _, value in generated}
    scale = len(generated) / len(truth) if generated and truth else 1.0
    p = CellDistribution(truth, vocabulary, prior_strength, levels)
    q = CellDistribution(generated, vocabulary, prior_strength, levels, scale)
    rewards = []
    for own in samples:
        exclude = q.own_counts(own)
        values = [share_ratio(p.prob(demo, value), q.prob(demo, value, exclude), cap) for demo, value in own]
        rewards.append(sum(values) / len(values) if values else 0.0)
    return rewards


def sequence_key(sequence: list[str]) -> str:
    return "-".join(sequence)


def sequence_class(sequence: list[str], surveyed: Counter, min_count: int) -> str:
    """The sequence itself when it was surveyed at least min_count times, else its class:
    number of activities x whether the day has work, school or neither.

    A rare sequence has almost no surveyed person in its cell, which makes its share look
    smaller than it is; the class is common enough to compare."""
    key = sequence_key(sequence)
    if surveyed[key] >= min_count:
        return key
    purpose = next((kind for kind in ("work", "school") if kind in sequence), "neither")
    return f"rare:{min(len(sequence), MAX_COUNT)}:{purpose}"


DEPARTURE_HOURS = 24


def departure_hour(minutes_after_origin: float) -> str:
    """Hour bin of the first departure, counted from the day origin (as in
    scripts/evaluate_population.py)."""
    return str(min(max(int(float(minutes_after_origin) // 60), 0), DEPARTURE_HOURS - 1))


# Clock hours of the first arrival at work and hours of work in the day; a value v falls
# in band i when EDGES[i-1] <= v < EDGES[i].
WORK_START_EDGES = (7, 8, 9, 10, 12, 15)
WORK_LENGTH_EDGES = (4, 7, 9, 11)
# Minutes of one stay.
DWELL_EDGES = (15, 30, 60, 120, 240, 480)


def band(value: float, edges: tuple) -> int:
    return sum(value >= edge for edge in edges)


def bands(edges: tuple) -> set[str]:
    """Every band the edges make."""
    return {str(index) for index in range(len(edges) + 1)}


def work_bands(stays: list[tuple[str, float, float]], day_origin_hour: float) -> tuple[str, str] | None:
    """(band of the first arrival at work, band of the total work time), or None without work.

    stays: (activity type, start, duration) of each activity, in minutes from the day origin."""
    work = [(start, duration) for activity, start, duration in stays if activity == "work"]
    if not work:
        return None
    start_hour = day_origin_hour + work[0][0] / 60.0
    hours = sum(duration for _, duration in work) / 60.0
    return str(band(start_hour, WORK_START_EDGES)), str(band(hours, WORK_LENGTH_EDGES))


def dwell_bands(activities: list[str], dwell_minutes: list[float]) -> list[tuple[str, str]]:
    """(activity type, dwell band) of the stays between the first and the last one, without work."""
    return [
        (str(activity), str(band(float(minutes), DWELL_EDGES)))
        for activity, minutes in list(zip(activities, dwell_minutes))[1:-1]
        if activity != "work"
    ]
