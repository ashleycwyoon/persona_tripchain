# Reward design notes

Why the rewards look the way they do, and the measurements behind the choices. The code
docstrings state only the rules. The numbers were measured on the data version named next
to them (v2, v3) and do not describe the current model. Which terms are on, and their
weights, is set in `rewards` of the GRPO train config.

## Distribution reward (`tripchain/distribution_reward.py`)

**Why.** Individual rewards compare each person with their own surveyed day. The same
persona can go home-work-home or not, so every person is pushed to the single most likely
answer and the generated population collapses onto a few patterns. This reward compares the
share the policy generates (Q) with the surveyed share (P) among similar people:
`clip(log P - log Q)`. Since `E_Q[log P - log Q] = -KL(Q || P)`, maximizing it moves the
policy towards P in every cell.

**Leave-one-out Q.** If a sample counted itself, a rare pattern seen once in a cell would get
Q >= 1/n and an almost always negative reward, even when the policy under-generates that
whole class of days.

**Balanced smoothing.** Q usually has more samples than P (four rollouts per person against one
surveyed day), so with the same prior it is smoothed less. For a value neither side has in a
cell, P/Q is then about (n_Q + prior) / (n_P + prior) at every level. On the v2 train rollouts a
sequence that never occurs in the ground truth got +1.42 on average, and -0.50 with one sample
per person. `balanced_smoothing` scales Q's prior and root floor by n_Q / n_P.

**Activity count.** The sequence term compares exact sequences, and rare ones are too sparse for
that. On v2, sequences outside the 12 most generated were 36% of the ground truth and 21% of the
generated days, yet their mean sequence reward was only +0.07. The count has few values, so its
cells are well estimated (3 activities: 54.5% generated vs 41.0%; 6 or more: 3.5% vs 10.3%).

**Trip mode by distance band.** Demographic cells cannot tell which trip's mode to change: a cell
with too much subway would also lose it on 15 km trips. On the v2 ground truth the 5 bands carry
0.52 bits about the mode, the 92 demographic cells 0.29. Occupation is dropped first in the
back-off because it explains mode least. Prior strength 100 had the best validation log-loss
(1.887 bits vs 2.333 for the demographic cells).

**Trip distance.** The distance-conditioned mode term cannot fix the overall mode shares when the
policy picks too many far places, because subway is then right for the band (v2 Pre-RL test:
trips of 10 km or more 19% vs 11%, under 3 km 22% vs 31%). Prior strength 100 had the best
validation log-loss (2.054 bits; 20: 2.059, 300: 2.056).

**Work schedule.** A per-person time reward scores a day against one surveyed day, which the most
common schedule meets best. Afternoon work was then generated half as often as surveyed (v3
validation, first arrival at work at 12 or later: 6.0% vs 13.3%; self-employed 5.4% vs 27.6%).

**Activity start and dwell apart.** The work-schedule pair spreads a work day over 35 bins, so the
reward of a short work day depends on its arrival band (v3 train rollouts: days under 4 h of work
were generated half as often as surveyed but had a mean reward of +0.03). `activity_start` and
`activity_dwell_includes_work` score the two apart. The departure from an activity is not scored:
it is the arrival plus the dwell (correlation 0.47 with the start reward on the v3 rollouts).

**Group sizes (`time_layers`).** The population layer sees a shift that every small cell shares and
none of them can tell from noise.

## Advantages (`scripts/prepare_policy_updates.py`)

**One pooled std.** Dividing each group by its own std would blow up groups whose samples nearly
tie to unit scale.

**Distribution terms are centered per cell, not per person.** Centered per person they would cancel
whenever a person's samples agree (37% of the v2 train people for Student1). The cell mean depends
only on the input, so it is a baseline. It removes the common level, which is negative
(-KL(Q || P)) and would push every pattern down, and keeps the differences between patterns.

**Trips outside the POI catalog.** Such a rollout has no realized schedule, and its stored
feasibility of 0 would rank it below its siblings and teach the Students to avoid places outside
Seoul. The realized term is therefore dropped for the whole group.

**The mode term is not passed on to Student1.** Student2's sampling decides the mode, not the
sequence.

**Ground-truth answers (`--reference-rollouts`).** A surveyed Student2 answer in one branch would
raise that branch's Student1 return above branches judged by the policy's own answers.

## Individual rewards (`tripchain/rewards.py`)

**`matched_denominator`.** Dividing by the longer sequence counts a sequence difference again in
location, dwell, trip mode and start time (v2 train rollouts: a sample 0.25 ahead in Activity was
1.12 ahead in the Student1 return).

**`location_excludes_home`.** The home dong is in the Students' input. With the home stays counted, a
day that misses every other activity of the survey still scored 1.0 on location.

**Weighted overlap.** `overlap - 0.1 x misplaced activities`. A fixed amount per misplaced activity is
easier to read than a share of the matched weight and ranks almost the same (dep train candidates:
the better of a person's two Student1 answers changed in 1% of the pairs). The overlap is not squared:
squaring put a day missing one short activity below the LCS F1. The 0.1 was chosen on example days,
not fitted. Repeated activities are paired for the highest score: pairing them with the longest stay
marked a day that left out one of two care stops as out of order too (87% of the order penalties
on the dep train candidates).

| Answer (survey: home, work 9 h, leisure 1 h, home) | LCS F1 | Squared, penalty 0.7 | Current |
|---|---|---|---|
| same | 1.00 | 1.00 | 1.00 |
| work and leisure swapped | 0.75 | 0.87 | 0.90 |
| no leisure | 0.86 | 0.80 | 0.89 |
| no work | 0.86 | 0.62 | 0.79 |

**`infeasible_penalty`.** One penalty for every infeasible day, whatever the cause (past 24 h, no
building for the activity in the dong, home outside Seoul). At 2.0 an infeasible day scores -1 or
less, below a feasible day with up to three unroutable modes. Its unroutable modes are not counted:
there is no final day, and the search also meets car and bicycle constraints in modes Student2 did
not choose.

**`mode_share_penalty`.** A per-leg count made every extra trip a further penalty, so longer days
scored lower even when the person's real day was long. That applies to Student1, which chooses the
number of trips. Student2 candidates are compared under one sequence, so they have the same number
of legs, and `student2_mode_per_violation` takes a fixed amount off for each unroutable mode.

## Weights of `configs/framework_grpo_train_v3dep.yaml`

The target is individual : distribution = 50 : 50 in spread (RMS), measured by
`scripts/measure_distribution_weights.py`. `scripts/run_v3_dep.sh` measures the two Student1
weights again on its own candidates.

- **Student1.** v3 SFT train rollouts (18,571 people x 4): individual 0.537, sequence 0.910,
  activity count 0.412, correlation 0.25, which gave 0.37 / 0.83. Without the Student2 time terms
  the individual spread fell to 0.310, which gives `sequence` 0.22 and `activity_count` 0.48.
- **Student2.** Individual 0.329, trip mode 0.514, first departure 0.528, trip distance 0.339. Mode
  and departure together equal the individual spread and trip distance has the departure spread, so
  the individual share is about 40%.
- **`work_schedule`, `activity_dwell`.** Each has the spread of the other Student2 terms (0.233;
  measured 0.546 and 0.241 on the v3 SFT train rollouts).

## Policy update (`scripts/train_group_relative.py`)

**Per-token ratios.** A response is about 240 tokens of mostly persona and reasoning text, while the
decisions are a few tokens. A length-averaged ratio hid large changes on those tokens, so the clip
never engaged.
