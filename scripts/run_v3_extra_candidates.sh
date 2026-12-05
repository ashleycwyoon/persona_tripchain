#!/usr/bin/env bash
# Extra train candidates for groups whose first candidates agree (scripts/select_extra_candidates.py),
# from the v3 SFT adapters like the v3 train rollouts they are added to:
#   A. Student1: people whose two samples (seeds 42, 43) have one activity sequence get up to
#      TRIES more samples until one differs; it gets two Student2 samples and their rollouts.
#   B. Student2: for every Student1 output with a trip (seeds 42, 43 and the ones of A) whose two
#      Student2 samples leave home in the same half hour, up to TRIES more samples until one differs.
# The rollouts land in v3/grpo_train_extra/{A/s2_sample1,A/s2_sample2,B/*}/rollouts.jsonl.
# Every step leaves v3/grpo_train_extra/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_extra_candidates.sh
# EXTRA_TRAIN / EXTRA_OUT / EXTRA_CFG / TRIES: the candidates to draw again for, the output, the
# config whose inference settings draw them, and the maximum number of tries.
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; TRAIN="${EXTRA_TRAIN:-$V3/grpo_train}"; OUT="${EXTRA_OUT:-$V3/grpo_train_extra}"; TRIES="${TRIES:-4}"
CFG="${EXTRA_CFG:-configs/framework_grpo_train_v3.yaml}"; PEOPLE="$DATA/processed_v2ctx/train/demographics_with_residence.jsonl"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/A" "$OUT/B"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
count() { [ -e "$1" ] && wc -l < "$1" || echo 0; }
s2() {  # student1 rows, seed, output
  $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$(count "$1")" --seed "$2" --student1-input "$1" --output "$3" --resume
}
roll() {  # student1, student2, output, rollout id
  flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$1" --student2 "$2" \
    --output "$3" --limit "$(count "$1")" --workers 16 --rollout-id "$4" --resume
}
echo "v3 extra candidates -> $OUT ($(date))"

# A. Student1 samples with a different activity sequence.
A="$OUT/A"
step a_select $PY scripts/select_extra_candidates.py sequences --student1 "$TRAIN"/s1_seed42/student1.jsonl \
  "$TRAIN"/s1_seed43/student1.jsonl --demographics "$PEOPLE" --people "$A/people_1.jsonl" --values "$A/sequences.json"
for try in $(seq 1 "$TRIES"); do
  n="$(count "$A/people_$try.jsonl")"; [ "$n" -gt 0 ] || break
  sed -e "s#^  test_demographics: .*#  test_demographics: $A/people_$try.jsonl#" "$CFG" > "$A/config_$try.yaml"
  grep -q "test_demographics: $A/people_$try.jsonl" "$A/config_$try.yaml" || { echo "bad config"; exit 2; }
  step "a_s1_$try" $PY scripts/run_student_inference_2gpu.py student1 --config "$A/config_$try.yaml" --gpus 0,1 \
    --batch-size 32 --limit "$n" --seed "$((43 + try))" --output "$A/try_$try.jsonl" --resume
  step "a_accept_$try" $PY scripts/select_extra_candidates.py accept --kind sequence --tried "$A/try_$try.jsonl" \
    --values "$A/sequences.json" --accepted "$A/student1.jsonl" --source "$A/people_1.jsonl" --people "$A/people_$((try + 1)).jsonl"
  tail -n 1 "$LOGS/a_accept_$try.log"
done
for sample in 1 2; do
  mkdir -p "$A/s2_sample$sample"
  step "a_s2_$sample" s2 "$A/student1.jsonl" "$((4400 + sample))" "$A/s2_sample$sample/student2.jsonl"
  step "a_roll_$sample" roll "$A/student1.jsonl" "$A/s2_sample$sample/student2.jsonl" \
    "$A/s2_sample$sample/rollouts.jsonl" "extra_s1_s2-$sample"
done

# B. Student2 samples that leave home in another half hour.
index=0
for source in "$TRAIN/s1_seed42" "$TRAIN/s1_seed43" "$A"; do
  index=$((index + 1)); name="$(basename "$source")"; B="$OUT/B/$name"; mkdir -p "$B"
  step "b_select_$name" $PY scripts/select_extra_candidates.py departures --student1 "$source/student1.jsonl" \
    --student2 "$source/s2_sample1/student2.jsonl" "$source/s2_sample2/student2.jsonl" \
    --people "$B/student1_1.jsonl" --values "$B/departures.json"
  for try in $(seq 1 "$TRIES"); do
    n="$(count "$B/student1_$try.jsonl")"; [ "$n" -gt 0 ] || break
    step "b_s2_${name}_$try" s2 "$B/student1_$try.jsonl" "$((5000 + index * 10 + try))" "$B/try_$try.jsonl"
    step "b_accept_${name}_$try" $PY scripts/select_extra_candidates.py accept --kind departure --tried "$B/try_$try.jsonl" \
      --values "$B/departures.json" --accepted "$B/student2.jsonl" --source "$B/student1_1.jsonl" --people "$B/student1_$((try + 1)).jsonl"
    tail -n 1 "$LOGS/b_accept_${name}_$try.log"
  done
  step "b_roll_$name" roll "$B/student1_1.jsonl" "$B/student2.jsonl" "$B/rollouts.jsonl" "extra_${name}_s2-3"
done
echo "v3 extra candidates finished ($(date))"
}
main "$@"; exit $?
