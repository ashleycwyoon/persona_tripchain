# PersonaTC

Persona-conditioned generation of one-day trip chains for Seoul residents, learned
from the KTDB 2021 household travel survey.

Two small language models (Qwen3.5-2B with LoRA adapters) write a person's day from
their demographics, and a fixed environment turns it into a routed, scheduled day:

- **Student1** writes a persona, its reasoning and the **activity sequence**.
- **Student2** writes its reasoning, the **location** (administrative dong) and
  **dwell time** of every activity, the time of leaving the first place, and the **main
  mode** of every trip.
- The **environment** picks POIs, routes every trip with GraphHopper, schedules the
  day and checks feasibility. It is not learned.

The Students are trained by supervised fine-tuning (SFT) on Teacher-written personas
and reasoning, then fine-tuned with rewards from the environment (GRPO). At test time
an infeasible day goes through a bounded refinement loop.

![PersonaTC framework](docs/figures/framework.png)

The figure shows the current model. Its source is in `docs/figures/src/`.

## How it works

**Students.** Prompts and answers are JSON. Each answer gives the reasons before the
decisions.

| | Reads | Writes |
|---|---|---|
| Student1 | demographics (gender, age, occupation, can_drive, residence; household size and composition, housing, income, cars, school level and workplace status when the survey has them) | `persona_bundle`, `reasoning1`, `activity_sequence` |
| Student2 | demographics and the Student1 answer | `reasoning2`, `location_dwell_by_activity`, `trip_modes` |

An invalid answer is generated again from the same prompt. There is no constrained
decoding. Attributes the survey left blank are left out of the prompt, not filled in.

**Teacher.** A larger model (Qwen2.5-32B) writes the persona and reasoning the Students learn to
write, in two calls (`prompts/teacher_prompt.md`). The first sees a person's survey facts and
the activity sequence of their day, and writes the persona and `reasoning1`; the second also
sees the places, times and trip modes, and writes `reasoning2`. A text that gives away what a
Student has to decide, or contradicts the survey, is written again.

**Data.** People of the KTDB 2021 survey whose answers cannot be true, such as a walk of 20 km in
two hours, are left out (1.6%); the others are split 70 / 10 / 20.

**Environment.** Each activity gets candidate POIs inside the dong Student2 named.
GraphHopper routes every trip in the mode Student2 named (walk, car, bus, subway;
bicycle time is walk time divided by 3). The day runs 1,440 minutes from 03:00, and
the last stay lasts until the day ends. A day is feasible when it starts at home,
every trip is routable, the car is where the traveler left it, and it ends within the day.
Work or school in one dong is one building all day. A bicycle can be taken anywhere, as Seoul
has public ones. A trip whose mode cannot be used at all (driving without a licence or where the
car is not, no route) is made by the quickest mode instead and counted as a mode violation. Days with an activity outside Seoul are set aside as
`outside_poi_coverage`.

**Rewards.** Two rules, the same for every person and group
(`configs/framework_grpo_train_v4.yaml`):

- *Individual rewards* say what fits this person better than similar people: the match with
  the person's own surveyed day minus the average match of the same answer with similar
  people's days (`tripchain/group_average.py`). They cover the activity sequence, the location
  and the trip mode, the last two on the activities matched with the surveyed day. An answer
  that fits everybody, such as home-work-home or the home dong, gains nothing by itself.
  A walk of more than 90 minutes takes a fixed amount off the trip mode. For Student2,
  feasibility is a condition and not a score: an answer that cannot be carried out always gets
  -1, and one that can gets +1 next to it. Student1 is scored on the activity sequence only.
- *Distribution rewards* say whether the share of an answer is right: P/Q - 1, where P is the
  surveyed and Q the generated share among similar people (occupation and age group). They are
  0 when the share is right. Student1 has one, the whole activity sequence; Student2 has the
  trip mode, trip distance, first departure, arrival at work, work time and dwell.

Each Student's distribution rewards have the same spread, and together as much as its
individual rewards (50:50).

**GRPO.** Every train person gets two Student1 answers, and each of those gets two
Student2 answers. Individual rewards are compared among one person's answers;
distribution rewards are added as they are. Each Student is updated with a clipped
policy-gradient step that stays close to its starting adapter.

**Result.** No model has been trained with the rewards above yet. An earlier model, with
earlier data and rewards, on the validation split (2,653 people, one generated day each;
`results/v2/v2ctxt_s1count_s2cell/`):

| | Ground truth | Model |
|---|---|---|
| Days that are home-work-home | 23.0% | 23.1% |
| Days with five or more activities | 23.4% | 21.9% |
| Activity sequence equal to the person's own | | 20.9% |
| Same dong, on matched activities | | 74.4% |
| Trip mode, on matched activities | | 35.9% |
| Feasible days | | 89.4% |
| Feasible days, among days inside Seoul | | 99.7% |

## Repository layout

| Path | Contents |
|---|---|
| `tripchain/` | The package: Student inference (`inference.py`, `parallel_inference.py`, `policy_runtime.py`), environment (`environment.py`, `poi.py`, `graphhopper.py`, `scheduling.py`, `optimizer.py`), rewards (`rewards.py`, `group_average.py`, `distribution_reward.py`, `trip_distance.py`, `trip_modes.py`), rollout and refinement (`rollout.py`, `refinement.py`), metrics (`population_metrics.py`), paths and config loading (`paths.py`, `common.py`, `residence.py`) |
| `scripts/` data | `prepare_ktdb_training_data.py` (with `ktdb_admin_registry.py`, `korean_admin_english.py`), `prepare_residence_data.py`, `build_train_ground_truth.py`, `build_trip_mode_data.py`, `rebuild_ground_truth_v2.py`, `build_context_v2.py`, `build_survey_split.py`, `restore_demolished_homes.py`, `calibrate_travel_time.py` |
| `scripts/` Teacher and SFT | `run_teacher.py`, `build_sft.py`, `train_student1.py`, `train_student2_tripmode.py` |
| `scripts/` generation | `run_student_inference.py`, `run_student_inference_2gpu.py`, `repair_student2_failures.py`, `start_graphhopper.sh`, `run_rollouts.py`, `run_rollouts_parallel.py`, `refine_infeasible.py` |
| `scripts/` GRPO | `measure_distribution_weights.py`, `prepare_policy_updates.py`, `train_group_relative.py` |
| `scripts/` evaluation | `evaluate_population.py`, `copy_similar_person.py` (the baseline without a model), `bootstrap_pair.py`, `visualize_population.py` |
| `scripts/run_v4.sh` | Train candidates, GRPO and validation in one pipeline |
| `configs/` | `student*_sft.yaml` (SFT), `framework_grpo_train_v4.yaml` (train rollouts and rewards), `framework_validation_v4.yaml` (evaluation), `poi_category_map.yaml` (which POIs can host each activity) |
| `prompts/`, `templates/` | The Teacher prompt; the chat template that limits the SFT loss to the answer |
| `tests/` | Unit tests of the environment, rewards, GRPO grouping and answer validation |

Every script starts with a docstring that says what it does, and `--help` lists its
options.

## Setup

```bash
git clone git@github.com:ashleycwyoon/persona_tripchain.git personaTC && cd personaTC
pip install -e ".[train,dev]"        # add the "teacher" extra where the Teacher runs
python -m pytest -q                  # no GPU or data needed
```

- Python 3.10 or newer. The reference runs used torch 2.5.1, transformers 5.13.0,
  peft 0.19.1, trl 1.7.1 and vllm 0.7.3.
- Two GPUs (the pipelines place jobs on GPU 0 and GPU 1; the reference machine had
  two 48 GB GPUs) and 16 CPU workers for the rollouts.
- A GraphHopper 11.0 server with a public-transit graph of Korea.

The repository holds code only. Three environment variables say where the rest lives:

| Variable | Default | Holds |
|---|---|---|
| `DATA_HOME` | `~/data` | raw survey data and derived datasets |
| `OUTPUT_HOME` | `~/outputs` | Teacher labels, adapters, rollouts, analyses |
| `HF_HUB_CACHE` | the Hugging Face default | downloaded model weights |

You must supply these inputs under `$DATA_HOME`:

- `KTDB_2021/①개인특성.csv` and `②이동특성.csv`, the KTDB 2021 microdata.
- `행정동코드_20210726(말소코드포함).xlsx`, the administrative-code workbook.
- `tripchain_1015/processed/testing/seoul_poi_catalog_by_admin_dong.parquet`, one
  row per Seoul POI with `poi_id`, `longitude`, `latitude`,
  `administrative_dong_code`, a name, and the OSM tag columns (`amenity`, `shop`,
  `office`, `leisure`, `tourism`, `healthcare`, `building`).
- `tripchain_1030/external/GraphHopper/` with `graphhopper-web-11.0.jar`, a JDK 17
  in `.jdk17/`, `gtfs.zip` and `config-pt-rebuilt.yml`.
- `tripchain_1030/external/osm/` with `south-korea-220101.osm.pbf` and `south-korea-260714.osm.pbf`
  (Geofabrik) and `HangJeongDong_ver_20211001.geojson`, for `scripts/restore_demolished_homes.py`: it
  adds the homes demolished since the survey to the POI catalog. Run it once before the rollouts.

Datasets are written to `$DATA_HOME/tripchain_1015` and `$DATA_HOME/tripchain_1030`,
and results to the same two folder names under `$OUTPUT_HOME`. The names are the
historical project names.

## Tutorial

Run every command from the repository root. Long steps can be interrupted: running
the same command again continues where it stopped.

```bash
DATA=$DATA_HOME/tripchain_1030
OUT=$OUTPUT_HOME/tripchain_1030
```

### 1. Data and Teacher texts

```bash
python scripts/prepare_ktdb_training_data.py     # Seoul residents, demographics, observed days
python scripts/prepare_residence_data.py         # add the home location
python scripts/build_train_ground_truth.py
python scripts/build_trip_mode_data.py           # main mode of every trip
python scripts/rebuild_ground_truth_v2.py        # processed_v2
python scripts/rebuild_ground_truth_v2.py --out-dir $DATA/processed_v3   # days as surveyed
python scripts/build_context_v2.py               # household, school and work attributes
python scripts/restore_demolished_homes.py       # the POI catalog with the homes of the survey year
python scripts/build_survey_split.py             # processed_v4: impossible answers out, new split

T=$OUT/teacher_v4; mkdir -p $T                   # Teacher (Qwen2.5-32B, vLLM), one process per GPU
python scripts/run_teacher.py --out $T/teacher_v4_shard0.jsonl --shard 0/2 --gpu 0 &
python scripts/run_teacher.py --out $T/teacher_v4_shard1.jsonl --shard 1/2 --gpu 1 & wait
python scripts/build_sft.py --labels $T/teacher_v4_shard0.jsonl $T/teacher_v4_shard1.jsonl
```

The split is 18,283 train, 2,612 validation and 5,224 test people.

### 2. SFT

```bash
python scripts/train_student1.py --config configs/student1_v4_sft.yaml --gpu 0
python scripts/train_student2_tripmode.py --config configs/student2_v4_sft.yaml --gpu 1
```

The two trainings can run at the same time. `--dry-run` checks the data without
training. The adapters are saved in `$OUTPUT_HOME/tripchain_1030/runs/`.

### 3. Rollouts, GRPO and evaluation

```bash
bash scripts/start_graphhopper.sh &              # keep it running; `curl localhost:8989/health` prints OK
bash scripts/run_v4.sh                     # train candidates, GRPO, validation
```

The pipeline measures the weights of the distribution rewards on its own candidates
(`scripts/measure_distribution_weights.py`) and writes the config it trained with. It writes
to `$OUT/v4/group/`:

- `grpo_train/`: the train candidates; `train_config.yaml`; `updates/`: the training records
- `grpo/student{1,2}/final`: the GRPO adapters
- `new_s1_new_s2/`: the validation answers and `rollouts.jsonl`
- `analysis/`: `metrics.json`
- `logs/`: one log per step; `state/`: the finished steps

To try the chain on two people first, run `scripts/run_student_inference.py`
(`student1`, then `student2`) with `--limit 2`, then `scripts/run_rollouts.py` and
`scripts/evaluate_population.py` on the result.

## Included data and results

| Path | Contents |
|---|---|
| `data/processed_v2/` | The v2 dataset: ground truth and demographics of the train, validation and test people, the split, the Teacher inputs and labels (`sft_build/`, `teacher_relabel/`) and the SFT examples (`sft/`) |
| `results/v2/<run>/analysis/` | `metrics.json`, paired bootstraps, comparison tables and figures of every run |
| `results/v2/<run>/*_validation/` | Validation answers of both Students and the final rollouts, gzipped (`student1.jsonl.gz`, `student2.jsonl.gz`, `rollouts.jsonl.gz`) |

`v2ctxt_s1count_s2cell` is the model of the result table above; the other folders are the runs
it is compared with and earlier experiments. Their pipelines and configs were removed from the
code after commit `8b6c033`; check that commit out to rerun them.
Adapters, train rollouts and the test-split rollouts are not included.

This is an earlier dataset with another split. It is not the input of the current code.

Rollouts and evaluation still need the location codebook, the POI catalog and
GraphHopper (see Setup). `data/processed_v2` is person-level data derived from the
KTDB 2021 survey: keep it inside the project and follow the KTDB terms of use.

## Reading the results

`metrics.json` from `scripts/evaluate_population.py`:

| Key | Meaning |
|---|---|
| `activity_sequence_exact_accuracy`, `activity_sequence_lcs_f1_mean` | activity sequence, per person |
| `location_dong_exact_on_lcs_no_home` (home stays left out), `dwell_within_30_min`, `trip_mode_accuracy_on_lcs` | decisions on matched activities, per person |
| `feasible_rate`, `status_counts` | feasibility in the environment |
| `distribution.population`, `distribution.subgroup_mean` | Jensen-Shannon divergence from the ground truth; lower is better |

A rollout row has `status` `ok`, `infeasible`, `outside_poi_coverage` or `failed`
(the routing server did not answer; such rows are retried with `--resume`).
`scripts/bootstrap_pair.py` gives a 95% interval for the difference between two
populations, and `scripts/visualize_population.py` draws the distributions.

## Development

```bash
python -m pytest -q
ruff check . && ruff format --check .
```

The KTDB preprocessing, the Teacher and the SFT trainers come from the earlier
`tripchain_1015` project (commit `637b7b0`); only their imports and paths were adapted.
