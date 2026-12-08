#!/usr/bin/env bash
# Generates days with the v3 models (Student1 trained with the LCS F1 sequence reward + Student2)
# for train people who can drive and have a household car, batch by batch, and stops as soon as
# TARGET people have a feasible day travelled only as car_driver (scripts/select_car_only.py).
# Each batch runs the same steps as the v3 validation (scripts/run_v3.sh, part 4).
# Every step leaves car_only/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_car_only.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; OUT="${CAR_OUT:-$V3/car_only}"; TARGET="${TARGET:-2000}"; BATCH="${BATCH:-1000}"
A1="${A1:-$V3/lcs/grpo/student1/final}"; A2="${A2:-$V3/lcs/grpo/student2/final}"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/inputs" "$OUT/configs"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
echo "v3 car-only -> $OUT ($(date))"
step prepare $PY scripts/select_car_only.py prepare --batch-size "$BATCH" \
  --demographics "$DATA/processed_v2ctx/train/demographics_with_residence.jsonl" --output-dir "$OUT/inputs"

for input in "$OUT"/inputs/batch_*.jsonl; do
  b="$(basename "$input" .jsonl)"; D="$OUT/$b"; CFG="$OUT/configs/$b.yaml"; mkdir -p "$D"
  N="$(wc -l < "$input")"
  # The validation config with this batch as the people to generate and the train survey days
  # as the reference the rollout rewards are scored against.
  sed -e "s#^  test_demographics: .*#  test_demographics: $input#" \
      -e "s#processed_v3/validation/ground_truth_tripmode.jsonl#processed_v3/train/ground_truth_tripmode.jsonl#" \
      configs/framework_v3_validation.yaml > "$CFG"
  grep -q "test_demographics: $input" "$CFG" && grep -q "processed_v3/train/" "$CFG" || { echo "bad config $CFG"; exit 2; }
  step "s1_$b" $PY scripts/run_student_inference_2gpu.py student1 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$N" --seed 42 --output "$D/student1.jsonl" --resume --adapter "$A1"
  step "s2_$b" $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" --resume --adapter "$A2"
  step "repair_$b" $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0
  step "roll_$b" flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
    --rollout-id "car_only_$b" --resume
  step "refine_$b" flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
    --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
    --level1-attempts 1 --workers 4 --gpus 0,1
  if $PY scripts/select_car_only.py select --rollouts "$OUT"/batch_*/rollouts.jsonl --output-dir "$OUT" --target "$TARGET"; then
    echo "v3 car-only reached $TARGET ($(date))"; return 0
  fi
done
echo "v3 car-only ran out of people before $TARGET ($(date))"; return 1
}
main "$@"; exit $?
