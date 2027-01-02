#!/usr/bin/env bash
# Train candidates, GRPO and validation of both Students with the rewards of
# configs/framework_grpo_train_v3group.yaml.
# Steps: train candidates (2 Student1 seeds x 2 Student2 samples) -> distribution weights measured
# on them (scripts/measure_distribution_weights.py) -> GRPO of both Students from the SFT adapters
# -> validation, compared with the dep run.
# Every step leaves v3/$NAME/state/<name>.done; re-running skips finished steps.
# Usage: [NAME=group] bash scripts/run_v3_group.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -uo pipefail

# main reads the whole file before running, so editing the script cannot change a running job.
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"; NAME="${NAME:-group}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; OUT="$V3/$NAME"; CANDS="$OUT/grpo_train"; D="$OUT/new_s1_new_s2"
BASE_CFG=configs/framework_grpo_train_v3group.yaml; TRAIN_CFG="$OUT/train_config.yaml"; CFG=configs/framework_v3dep_validation.yaml
N=2653; N_TRAIN=18574; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3dep_sft/final"
A1="$OUT/grpo/student1/final"; A2="$OUT/grpo/student2/final"; LOCK="$V3/.rollout.lock"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
for adapter in "$SFT1" "$SFT2"; do
  [ -e "$adapter/adapter_model.safetensors" ] || { echo "no SFT adapter: $adapter"; exit 2; }
done
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }
mkdir -p "$OUT/state" "$OUT/logs" "$OUT/updates" "$OUT/analysis" "$CANDS" "$D"; rm -f "$OUT/state/FAILED"

step() {
  local name="$1"; shift
  [ -e "$OUT/state/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$OUT/logs/$name.log" 2>&1 || { echo "FAILED $name: $OUT/logs/$name.log"; touch "$OUT/state/FAILED"; return 1; }
  touch "$OUT/state/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
infer() {  # student config gpus limit seed output [options]
  $PY scripts/run_student_inference_2gpu.py "$1" --config "$2" --gpus "$3" --batch-size 32 \
    --limit "$4" --seed "$5" --output "$6" --resume "${@:7}"
}
roll() {  # config student1 student2 output limit rollout-id
  flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$1" --student1 "$2" --student2 "$3" \
    --output "$4" --limit "$5" --workers 16 --rollout-id "$6" --resume
}
lane() {  # gpu seed sample
  local dir="$CANDS/s1_seed$2"; mkdir -p "$dir/s2_sample$3"
  if [ "$3" = 1 ]; then step "cand_s1_$2" infer student1 "$BASE_CFG" "$1" "$N_TRAIN" "$2" "$dir/student1.jsonl" || return 1
  else while [ ! -e "$OUT/state/cand_s1_$2.done" ]; do [ -e "$OUT/state/FAILED" ] && return 1; sleep 30; done; fi
  step "cand_s2_$2_$3" infer student2 "$BASE_CFG" "$1" "$N_TRAIN" "$(($2 * 100 + $3))" "$dir/s2_sample$3/student2.jsonl" \
    --student1-input "$dir/student1.jsonl" || return 1
  step "cand_roll_$2_$3" roll "$BASE_CFG" "$dir/student1.jsonl" "$dir/s2_sample$3/student2.jsonl" \
    "$dir/s2_sample$3/rollouts.jsonl" "$N_TRAIN" "train_${NAME}_s1-$2_s2-$3"
}
grpo() {  # student gpu sft-adapter
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$OUT/updates/$1_updates.jsonl" \
    --adapter "$3" --output "$OUT/grpo/$1" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/$1"/checkpoint-*/optimizer.pt
}
echo "v3 $NAME -> $OUT ($(date))"

# 1. Train candidates: four lanes, two per GPU.
lane 0 42 1 & P1=$!; lane 0 42 2 & P2=$!; lane 1 43 1 & P3=$!; lane 1 43 2 & P4=$!
wait $P1 $P2 $P3 $P4
[ -e "$OUT/state/FAILED" ] && return 1
ROLLS=("$CANDS"/s1_seed*/s2_sample*/rollouts.jsonl)
[ "${#ROLLS[@]}" = 4 ] || { echo "expected 4 candidate files"; return 1; }

# 2. Weights, updates, GRPO of both Students at once, one per GPU.
step weights $PY scripts/measure_distribution_weights.py "${ROLLS[@]}" --config "$BASE_CFG" --write "$TRAIN_CFG" || return 1
step prep_updates $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" --output-dir "$OUT/updates" --config "$TRAIN_CFG" || return 1
step grpo_student2 grpo student2 0 "$SFT2" & S2=$!
step grpo_student1 grpo student1 1 "$SFT1"
wait "$S2"
[ -e "$OUT/state/FAILED" ] && return 1

# 3. Validation.
step val_s1 infer student1 "$CFG" 0,1 "$N" 42 "$D/student1.jsonl" --adapter "$A1" || return 1
step val_s2 infer student2 "$CFG" 0,1 "$N" 42 "$D/student2.jsonl" --student1-input "$D/student1.jsonl" --adapter "$A2" || return 1
step val_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0 || return 1
step val_roll roll "$CFG" "$D/student1.jsonl" "$D/student2.jsonl" "$D/rollouts_initial.jsonl" "$N" "post_rl_v3_$NAME" || return 1
step val_refine flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
  --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
  --level1-attempts 1 --workers 4 --gpus 0,1 || return 1
step val_eval $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/new_s1_new_s2" --limit "$N" || return 1
step boot_dep $PY scripts/bootstrap_pair.py --truth "$GT" --a "$V3/dep/new_s1_new_s2/rollouts.jsonl" \
  --b "$D/rollouts.jsonl" --labels "dep,$NAME" --workers 8 --output "$OUT/analysis/bootstrap_dep_vs_$NAME.json" || return 1
echo "v3 $NAME finished ($(date))"
}
main "$@"; exit $?
