"""Population-level reward: does a group of similar people get the right spread?

Individual rewards compare each person with their own ground truth. Under
aleatoric uncertainty (the same persona can go home-work-home or not) every
person is then pushed to the single most likely answer, and the generated
population collapses onto a few patterns. This reward compares, within a cell of
similar people (occupation x age bucket x gender), the distribution the current
policy generates (Q) with the train ground-truth distribution (P):

    r(x) = clip(log P_cell(x) - log Q_cell(x), -clip, clip)

Over-generated values (Q > P) are penalized and under-generated ones rewarded;
E_Q[r] = -KL(Q || P), so maximizing it moves the policy towards P per cell.

P comes from the train split only (no test data). Small cells are smoothed
towards their parent (occupation x age -> occupation -> everyone), and the root
gets an add-epsilon floor so unseen values have finite log-probabilities.

Q is estimated from the rollouts being trained on, i.e. from the policy that
generated them (offline, one round), with the same smoothing.

Q for each sample is always counted without that sample itself (leave-one-out).
With self-inclusion, a rare (e.g. long, many-activity) pattern seen once in a
cell gets Q >= 1/n and an almost always negative reward even when the policy
under-generates that whole class of days.

Q usually has more samples than P (two Student1 outputs and four rollouts per
train person against one observed day). With the same prior strength and root
floor, Q is then smoothed less than P: for a value that neither side has in a
cell, P/Q is about (n_Q + prior) / (n_P + prior) at every level, up to 2 per
level for the sequences. On the v2 train rollouts a sequence that never occurs
in the train ground truth got +1.42 on average, -0.50 with one sample per
person. `balanced=True` (rewards.distribution.balanced_smoothing) multiplies
Q's prior strength and root floor by n_Q / n_P, so both sides are smoothed by
the same number of people.

Activity count (activity_count_rewards, Student1) uses the same reward on the number
of activities of the day (1 ... 9+, as scripts/evaluate_population.py counts them), in
the same demographic cells as the sequence. The sequence reward compares exact
sequences, and the long tail of rare sequences is too sparse for that: on the v2 train
rollouts the sequences outside the 12 most generated ones are 36% of the ground truth
and 21% of the generated days (log ratio +0.55), but their mean sequence reward is
+0.07, and below the cell mean once Q is smoothed like P. The count has few values, so
its cells are well estimated: 3 activities 54.5% generated vs 41.0%, 6 or more 3.5% vs
10.3%. A long day then gets the signal whether or not its exact sequence was observed.

First departure (build_departure_rewards) uses the same reward on the hour the
person first leaves home, within cells that also carry the first out-of-home
activity (work leaves at 8, shopping at 13): (purpose x occupation x age x
gender) -> ... -> (purpose) -> everyone. It goes to Student2, whose first home
dwell is the departure time (the day starts at home at the day origin).

Trip mode can instead use distance-conditioned cells (build_distribution_rewards
with trip bands, tripchain/trip_distance.py): (distance band x occupation x age x
gender) -> (band x age x gender) -> (band x age) -> (band) -> everyone. The
demographic-only cells cannot tell which trip's mode to change (a cell with too
much subway also loses subway on 15 km trips); the band carries most of the mode
information (v2 train GT: 0.52 bits from 5 bands vs 0.29 from 92 demographic
cells). Occupation is dropped first because it explains mode least; the validation
log-loss of the smoothed P was best with this order and prior strength 100
(1.887 bits vs 2.333 for the demographic cells). A rollout's own trips are left
out of Q per cell, so a trip in another band does not change this trip's Q.

Trip distance (distance_band_rewards, Student2) uses the same reward on each trip's
distance band, in cells of the trip purpose (the activity the trip arrives at):
(purpose x occupation x age x gender) -> (purpose x age x gender) -> (purpose x age)
-> (purpose) -> everyone. The distance-conditioned mode reward cannot fix the
overall mode shares when the policy picks too many far locations (v2 Pre-RL test:
10 km+ trips 19% vs GT 11%, <3 km 22% vs 31%), since subway is then right per band.

Work schedule (work_schedule_rewards, Student2) uses the same reward on the pair
(clock band of the first arrival at work, band of the day's total work time) of a
day with work, in the demographic cells of the sequence (occupation first). The
per-person time rewards score a day against one surveyed day of that person, which
is best met by the most common schedule; afternoon and short work days were then
generated half as often as surveyed (v3 validation: first arrival at work at 12 or
later 6.0% of work days vs GT 13.3%, self-employed 5.4% vs 27.6%).

Activity dwell (activity_dwell_rewards, Student2) uses it on the dwell band of each
activity other than work and the first and last stay, in cells of the activity type
x demographics (the levels of the trip distance). It keeps those dwell times on the
surveyed distribution when the per-person dwell reward is switched off.

The work-schedule pair spreads a work day over 35 bins, and the reward of a short work day
then depends on its arrival band (v3 train rollouts: days under 4 h of work were generated
half as often as surveyed but had a mean reward of +0.03). The two bands are scored apart
instead: activity start (activity_start_rewards, Student2) scores the clock band of the
arrival at every activity after the first stay, the return home included, in the cells of
the dwell term, and dwell_bins(include_work=True) puts the work stays into the
activity-dwell term with bands that split the long stays (DWELL_EDGES_WITH_WORK). The
departure from an activity is not scored: it is the arrival plus the dwell (the reward on
its band had a correlation of 0.47 with the start reward on the v3 train rollouts).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable

from .population_metrics import MAX_COUNT, age_bucket

# Finest cell first; each level is backed off to the next one.
LEVELS = (
    ("occupation", "age", "gender"),
    ("occupation", "age"),
    ("occupation",),
    (),
)
# Trip mode with distance bands; "band" is read from demographics["distance_band"].
MODE_DISTANCE_LEVELS = (
    ("band", "occupation", "age", "gender"),
    ("band", "age", "gender"),
    ("band", "age"),
    ("band",),
    (),
)
# Trip distance band; "purpose" is read from demographics["trip_purpose"].
DISTANCE_LEVELS = (
    ("purpose", "occupation", "age", "gender"),
    ("purpose", "age", "gender"),
    ("purpose", "age"),
    ("purpose",),
    (),
)
# Layers of the time terms (first departure, work schedule, activity dwell): the same reward
# with the cells of one group size. "cell" is the chain above; "occupation" starts from the
# occupation (hundreds to thousands of people), "population" from everyone, which sees a
# shift that every small cell shares and none of them can tell from noise. The activity
# type (and the first activity of the first departure) stays in every layer.
DEMOGRAPHIC_LAYERS = {"cell": LEVELS, "occupation": LEVELS[2:], "population": LEVELS[3:]}
MODE_DISTANCE_POPULATION = MODE_DISTANCE_LEVELS[3:]
ACTIVITY_LAYERS = {
    "cell": DISTANCE_LEVELS,
    "occupation": (("purpose", "occupation"), ("purpose",), ()),
    "population": DISTANCE_LEVELS[3:],
}


def cell_values(demographics: dict[str, Any]) -> dict[str, str]:
    """The cell coordinates of one person (and of one trip, when it carries a distance band or a purpose)."""
    return {
        "occupation": str(demographics.get("occupation", "unknown")),
        "age": age_bucket(demographics.get("age", 0)),
        "gender": str(demographics.get("gender", "unknown")),
        "band": str(demographics.get("distance_band", "")),
        "purpose": str(demographics.get("trip_purpose", "")),
    }


def cell_keys(
    demographics: dict[str, Any], context: str | None = None, levels: tuple = LEVELS
) -> list[tuple[str, ...]]:
    """Finest cell first. With a context (e.g. the first activity), every level is
    prefixed by it and the context-free root () comes last. Levels of one
    distribution have distinct lengths, so their keys never collide."""
    values = cell_values(demographics)
    keys = [tuple(values[name] for name in level) for level in levels]
    if context is None:
        return keys
    return [(str(context), *key) for key in keys] + [()]


class CellDistribution:
    """Hierarchically smoothed categorical distribution per demographic cell."""

    def __init__(
        self,
        items: Iterable[tuple],
        vocabulary: set[str],
        prior_strength: float,
        root_epsilon: float = 0.5,
        levels: tuple = LEVELS,
    ):
        """items: (demographics, value) or (demographics, value, context); a
        distribution uses context for all of its items or for none."""
        self.levels = levels
        # Keys of different levels differ in length, so one dict holds all levels.
        self.counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for demographics, value, *context in items:
            for key in cell_keys(demographics, context[0] if context else None, levels):
                self.counts[key][value] += 1
        self.vocabulary_size = max(1, len(vocabulary))
        self.prior_strength = float(prior_strength)
        self.root_epsilon = float(root_epsilon)

    def prob(
        self,
        demographics: dict[str, Any],
        value: str,
        exclude: Counter | None = None,
        context: str | None = None,
        exclude_by_key: dict[tuple[str, ...], Counter] | None = None,
    ) -> float:
        """exclude: value counts of one sample (with these demographics) to leave out
        at every level. exclude_by_key: per-cell counts to leave out instead, for a
        sample whose items fall into different cells (own_counts_by_key)."""
        keys = cell_keys(demographics, context, self.levels)
        if exclude_by_key is None:
            exclude = exclude or Counter()
            exclude_by_key = {key: exclude for key in keys}
        empty = Counter()

        def counts(key):
            cell = self.counts.get(key) or Counter()
            own = exclude_by_key.get(key, empty)
            return cell[value] - own[value], sum(cell.values()) - sum(own.values())

        hit, total = counts(keys[-1])
        probability = (hit + self.root_epsilon) / (total + self.root_epsilon * self.vocabulary_size)
        for key in reversed(keys[:-1]):
            hit, total = counts(key)
            if total <= 0:
                continue
            probability = (hit + self.prior_strength * probability) / (total + self.prior_strength)
        return probability

    def own_counts_by_key(self, items: Iterable[tuple[dict[str, Any], str]]) -> dict[tuple[str, ...], Counter]:
        """Per-cell value counts of one sample's items, for leave-one-out."""
        own: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for demographics, value in items:
            for key in cell_keys(demographics, None, self.levels):
                own[key][value] += 1
        return own


def log_ratio(
    target: CellDistribution,
    policy: CellDistribution,
    demographics: dict[str, Any],
    value: str,
    clip: float,
    exclude: Counter | None = None,
) -> float:
    """clip(log P(value) - log Q(value)) in the person's cell; `exclude` is left out of Q."""
    ratio = math.log(target.prob(demographics, value)) - math.log(policy.prob(demographics, value, exclude))
    return max(-clip, min(clip, ratio))


def in_policy(items: list, counted: list[bool] | None) -> list:
    """The generated items Q is counted from.

    counted[i] is False for an item that is scored but is not a sample of the current
    policy: a rollout of an earlier policy whose reward is refreshed against a newer
    sample, or an extra candidate that was drawn because the first ones were identical.
    None: every item counts."""
    return items if counted is None else [item for item, keep in zip(items, counted) if keep]


def policy_scale(policy_items: int, truth_items: int, balanced: bool) -> float:
    """Factor on Q's prior strength and root floor: n_Q / n_P when balanced, else 1."""
    return policy_items / truth_items if balanced and policy_items and truth_items else 1.0


def sequence_key(sequence: list[str]) -> str:
    return "-".join(sequence)


def activity_count_bucket(sequence: list[str]) -> str:
    """Number of activities of a day, capped as in the activity-count metric."""
    return str(min(len(sequence), MAX_COUNT))


def activity_count_rewards(
    branches: list[tuple[dict[str, Any], list[str]]],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    counted: list[bool] | None = None,
    levels: tuple = LEVELS,
) -> list[float]:
    """Activity-count reward per Student1 branch, in the demographic cells of the sequence reward.

    branches: (demographics, activity_sequence) of each generated Student1 output.
    truth:    (demographics, activity_sequence, ...) of the train ground truth.
    Q for each branch is counted without that branch (counted: see in_policy).
    """
    true_counts = [(demo, activity_count_bucket(seq)) for demo, seq, *_ in truth]
    policy_counts = [(demo, activity_count_bucket(seq)) for demo, seq in branches]
    vocabulary = {str(count) for count in range(1, MAX_COUNT + 1)}
    sample = in_policy(policy_counts, counted)
    scale = policy_scale(len(sample), len(true_counts), balanced)
    p = CellDistribution(true_counts, vocabulary, prior_strength, levels=levels)
    q = CellDistribution(sample, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    own = counted or [True] * len(policy_counts)
    return [
        log_ratio(p, q, demo, value, clip, Counter([value]) if keep else None)
        for (demo, value), keep in zip(policy_counts, own)
    ]


def build_distribution_rewards(
    branches: list[tuple[dict[str, Any], list[str]]],
    rollouts: list[tuple],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    mode_prior_strength: float | None = None,
    balanced: bool = False,
    counted_branches: list[bool] | None = None,
    counted: list[bool] | None = None,
    levels: tuple = LEVELS,
    mode_levels: tuple = MODE_DISTANCE_LEVELS,
) -> tuple[list[float], list[float]]:
    """Sequence reward per Student1 branch and mean trip-mode reward per rollout.

    branches: (demographics, activity_sequence) of each generated Student1 output.
    rollouts: (demographics, trip_modes) of each generated Student2 output, or
              (demographics, trip_modes, trip_bands) for distance-conditioned cells.
    truth:    (demographics, activity_sequence, trip_modes[, trip_bands]) of the
              train ground truth; bands are used only when every item has them.
    Q for each sample is counted without that sample (the branch's sequence, or
    all trip modes of the rollout). counted_branches / counted: see in_policy.
    """
    distance = bool(truth) and all(len(item) > 3 for item in truth) and all(len(item) > 2 for item in rollouts)
    true_sequences = [(demo, sequence_key(seq)) for demo, seq, *_ in truth]
    policy_sequences = [(demo, sequence_key(seq)) for demo, seq in branches]
    vocabulary = {value for _, value in true_sequences} | {value for _, value in policy_sequences}
    p_sequence = CellDistribution(true_sequences, vocabulary, prior_strength, levels=levels)
    sample = in_policy(policy_sequences, counted_branches)
    scale = policy_scale(len(sample), len(true_sequences), balanced)
    q_sequence = CellDistribution(sample, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    sequence_rewards = [
        log_ratio(p_sequence, q_sequence, demo, value, clip, Counter([value]) if keep else None)
        for (demo, value), keep in zip(policy_sequences, counted_branches or [True] * len(policy_sequences))
    ]

    if distance:
        return sequence_rewards, distance_mode_rewards(
            rollouts,
            truth,
            prior_strength if mode_prior_strength is None else mode_prior_strength,
            clip,
            balanced,
            counted,
            mode_levels,
        )
    true_modes = [(demo, mode) for demo, _, modes, *_ in truth for mode in modes]
    policy_modes = [(demo, mode) for demo, modes, *_ in rollouts for mode in modes]
    vocabulary = {mode for _, mode in true_modes} | {mode for _, mode in policy_modes}
    p_mode = CellDistribution(true_modes, vocabulary, prior_strength, levels=levels)
    sample = [(demo, mode) for demo, modes, *_ in in_policy(rollouts, counted) for mode in modes]
    scale = policy_scale(len(sample), len(true_modes), balanced)
    q_mode = CellDistribution(sample, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    mode_rewards = []
    for (demo, modes, *_), keep in zip(rollouts, counted or [True] * len(rollouts)):
        own = Counter(modes) if keep else None
        mode_rewards.append(
            sum(log_ratio(p_mode, q_mode, demo, mode, clip, own) for mode in modes) / len(modes) if modes else 0.0
        )
    return sequence_rewards, mode_rewards


def distance_mode_rewards(
    rollouts: list[tuple],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    counted: list[bool] | None = None,
    levels: tuple = MODE_DISTANCE_LEVELS,
) -> list[float]:
    """Mean per-trip mode reward in (distance band x demographic) cells.

    A trip without a band (more modes than locations) is skipped."""

    def items(demo, modes, bands):
        return [({**demo, "distance_band": band}, mode) for mode, band in zip(modes, bands)]

    true_items = [item for demo, _, modes, bands in truth for item in items(demo, modes, bands)]
    policy = [items(demo, modes, bands) for demo, modes, bands in rollouts]
    vocabulary = {mode for _, mode in true_items} | {mode for own in policy for _, mode in own}
    p = CellDistribution(true_items, vocabulary, prior_strength, levels=levels)
    policy_items = [item for own in in_policy(policy, counted) for item in own]
    scale = policy_scale(len(policy_items), len(true_items), balanced)
    q = CellDistribution(policy_items, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    rewards = []
    for own, keep in zip(policy, counted or [True] * len(policy)):
        if not own:
            rewards.append(0.0)
            continue
        exclude = q.own_counts_by_key(own if keep else [])
        values = [
            max(-clip, min(clip, math.log(p.prob(demo, mode)) - math.log(q.prob(demo, mode, exclude_by_key=exclude))))
            for demo, mode in own
        ]
        rewards.append(sum(values) / len(values))
    return rewards


def distance_band_rewards(
    rollouts: list[tuple],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    levels: tuple = DISTANCE_LEVELS,
    counted: list[bool] | None = None,
) -> list[float]:
    """Mean per-trip distance-band reward in (trip purpose x demographic) cells.

    rollouts / truth: (demographics, trip purposes, trip bands); a trip's purpose is
    the activity it arrives at. Q for each rollout leaves out its own trips per cell.
    """

    def items(demo, purposes, bands):
        return [({**demo, "trip_purpose": purpose}, band) for purpose, band in zip(purposes, bands)]

    true_items = [item for demo, purposes, bands in truth for item in items(demo, purposes, bands)]
    policy = [items(demo, purposes, bands) for demo, purposes, bands in rollouts]
    vocabulary = {band for _, band in true_items} | {band for own in policy for _, band in own}
    p = CellDistribution(true_items, vocabulary, prior_strength, levels=levels)
    policy_items = [item for own in in_policy(policy, counted) for item in own]
    scale = policy_scale(len(policy_items), len(true_items), balanced)
    q = CellDistribution(policy_items, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    rewards = []
    for own, keep in zip(policy, counted or [True] * len(policy)):
        if not own:
            rewards.append(0.0)
            continue
        exclude = q.own_counts_by_key(own if keep else [])
        values = [
            max(-clip, min(clip, math.log(p.prob(demo, band)) - math.log(q.prob(demo, band, exclude_by_key=exclude))))
            for demo, band in own
        ]
        rewards.append(sum(values) / len(values))
    return rewards


DEPARTURE_HOURS = 24


def departure_hour(minutes_after_origin: float) -> str:
    """Hour bin of the first departure, counted from the day origin (as in
    scripts/evaluate_population.py)."""
    return str(min(max(int(float(minutes_after_origin) // 60), 0), DEPARTURE_HOURS - 1))


def build_departure_rewards(
    rollouts: list[tuple[dict[str, Any], str, str] | None],
    truth: list[tuple[dict[str, Any], str, str]],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    levels: tuple = LEVELS,
    counted: list[bool] | None = None,
) -> list[float]:
    """First-departure reward per rollout (0 for a rollout without one).

    rollouts: (demographics, first out-of-home activity, departure hour) of each
              generated rollout, or None for a home-only day.
    truth:    the same for each train ground-truth day that leaves home.
    Q for each rollout is counted without that rollout.
    """
    vocabulary = {str(hour) for hour in range(DEPARTURE_HOURS)}
    p = CellDistribution(
        [(demo, hour, purpose) for demo, purpose, hour in truth], vocabulary, prior_strength, levels=levels
    )
    policy_items = [
        (demo, hour, purpose) for item in in_policy(rollouts, counted) if item for demo, purpose, hour in [item]
    ]
    scale = policy_scale(len(policy_items), len(truth), balanced)
    q = CellDistribution(policy_items, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    rewards = []
    for item, keep in zip(rollouts, counted or [True] * len(rollouts)):
        if item is None:
            rewards.append(0.0)
            continue
        demo, purpose, hour = item
        value = math.log(p.prob(demo, hour, context=purpose)) - math.log(
            q.prob(demo, hour, Counter([hour]) if keep else None, context=purpose)
        )
        rewards.append(max(-clip, min(clip, value)))
    return rewards


# Clock hours of the first arrival at work and hours of work in the day; a value v falls
# in band i when EDGES[i-1] <= v < EDGES[i].
WORK_START_EDGES = (7, 8, 9, 10, 12, 15)
WORK_LENGTH_EDGES = (4, 7, 9, 11)
# Clock hours of the arrival at an activity.
ACTIVITY_START_EDGES = (7, 8, 9, 10, 12, 15, 18, 21)
# Minutes of one stay.
DWELL_EDGES = (15, 30, 60, 120, 240, 480)
# With the work stays: 4-7 h, 7-9 h, 9-11 h and 11 h+ are apart, as in WORK_LENGTH_EDGES.
DWELL_EDGES_WITH_WORK = (15, 30, 60, 120, 240, 420, 540, 660)


def band(value: float, edges: tuple) -> int:
    return sum(value >= edge for edge in edges)


def work_schedule_bin(stays: list[tuple[str, float, float]], day_origin_hour: float) -> str | None:
    """Band pair of a day's work, or None without work.

    stays: (activity type, start, duration) of each activity, in minutes from the day origin."""
    work = [(start, duration) for activity, start, duration in stays if activity == "work"]
    if not work:
        return None
    start_hour = day_origin_hour + work[0][0] / 60.0
    hours = sum(duration for _, duration in work) / 60.0
    return f"{band(start_hour, WORK_START_EDGES)}_{band(hours, WORK_LENGTH_EDGES)}"


def dwell_bins(
    activities: list[str], dwell_minutes: list[float], include_work: bool = False
) -> tuple[list[str], list[str]]:
    """(activity types, dwell bands) of the stays between the first and the last one.

    Without work and in DWELL_EDGES bands, or with include_work every activity type in
    DWELL_EDGES_WITH_WORK bands."""
    edges = DWELL_EDGES_WITH_WORK if include_work else DWELL_EDGES
    kept = [
        (str(activity), str(band(float(minutes), edges)))
        for activity, minutes in list(zip(activities, dwell_minutes))[1:-1]
        if include_work or activity != "work"
    ]
    return [activity for activity, _ in kept], [value for _, value in kept]


def start_bins(stays: list[tuple[str, float, float]], day_origin_hour: float) -> tuple[list[str], list[str]]:
    """(activity types, arrival clock bands) of the stays after the first one (stays as above)."""
    kept = stays[1:]
    return (
        [str(activity) for activity, _, _ in kept],
        [str(band(day_origin_hour + start / 60.0, ACTIVITY_START_EDGES)) for _, start, _ in kept],
    )


def activity_start_rewards(
    rollouts: list[tuple],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    counted: list[bool] | None = None,
    levels: tuple = DISTANCE_LEVELS,
) -> list[float]:
    """Mean per-activity arrival-band reward in (activity type x demographic) cells.

    rollouts / truth: (demographics, activity types, arrival bands) from start_bins; a rollout
    without a realized schedule has no activities and gets 0."""
    return distance_band_rewards(rollouts, truth, prior_strength, clip, balanced, levels, counted)


def work_schedule_rewards(
    rollouts: list[tuple[dict[str, Any], str] | None],
    truth: list[tuple[dict[str, Any], str]],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    levels: tuple = LEVELS,
    counted: list[bool] | None = None,
) -> list[float]:
    """Work-schedule reward per rollout (0 for None: no work, or no realized schedule).

    rollouts / truth: (demographics, work_schedule_bin). Q is counted without the rollout."""
    vocabulary = {
        f"{start}_{length}"
        for start in range(len(WORK_START_EDGES) + 1)
        for length in range(len(WORK_LENGTH_EDGES) + 1)
    }
    p = CellDistribution(truth, vocabulary, prior_strength, levels=levels)
    policy_items = [item for item in in_policy(rollouts, counted) if item]
    scale = policy_scale(len(policy_items), len(truth), balanced)
    q = CellDistribution(policy_items, vocabulary, prior_strength * scale, 0.5 * scale, levels=levels)
    return [
        log_ratio(p, q, item[0], item[1], clip, Counter([item[1]]) if keep else None) if item else 0.0
        for item, keep in zip(rollouts, counted or [True] * len(rollouts))
    ]


def activity_dwell_rewards(
    rollouts: list[tuple],
    truth: list[tuple],
    prior_strength: float,
    clip: float,
    balanced: bool = False,
    levels: tuple = DISTANCE_LEVELS,
    counted: list[bool] | None = None,
) -> list[float]:
    """Mean per-activity dwell-band reward in (activity type x demographic) cells.

    rollouts / truth: (demographics, activity types, dwell bands) from dwell_bins. The cells and
    the leave-one-out are those of the trip distance, with the activity type as the purpose."""
    return distance_band_rewards(rollouts, truth, prior_strength, clip, balanced, levels, counted)
