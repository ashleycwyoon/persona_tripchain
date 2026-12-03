#!/usr/bin/env bash
# v3 timedist (scripts/run_v3_timedist.sh, the same rewards) trained with the extra candidates of
# scripts/run_v3_extra_candidates.sh: for people whose two Student1 samples had one activity
# sequence, and for Student1 outputs whose two Student2 samples left home in the same half hour,
# candidates were drawn again until one differed. They are scored and trained on but not counted
# as samples of the policy (prepare_policy_updates.py --extra-rollouts).
# Validation: new Student1 + new Student2, compared with v3 LCS and with timedist.
# Every step leaves v3/extra/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_extra.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; OUT="$V3/extra"; LCS="$V3/lcs/post_rl_validation"
TRAIN_CFG=configs/framework_grpo_train_v3_timedist.yaml; CFG=configs/framework_v3_validation.yaml
N=2653; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3_sft/final"
A1="$OUT/grpo/student1/final"; A2="$OUT/grpo/student2/final"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/updates" "$OUT/analysis"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
grep -q "^    work_schedule: 0.43$" "$TRAIN_CFG" && grep -q "^    dwell: 0.0$" "$TRAIN_CFG" || { echo "$TRAIN_CFG: unexpected weights"; exit 2; }
EXTRA=("$V3"/grpo_train_extra/A/s2_sample*/rollouts.jsonl "$V3"/grpo_train_extra/B/*/rollouts.jsonl)
[ -e "$V3/grpo_train_extra/state/b_roll_A.done" ] || { echo "run scripts/run_v3_extra_candidates.sh first"; exit 2; }
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
grpo() {  # student gpu sft-adapter
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$OUT/updates/$1_updates.jsonl" \
    --adapter "$3" --output "$OUT/grpo/$1" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/$1"/checkpoint-*/optimizer.pt
}
validate() {  # name student1-adapter
  local D="$OUT/$1" S1="$2"
  step "s2_$1" $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" --resume --adapter "$A2"
  step "repair_$1" $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --student1-adapter "$S1" --student2-adapter "$A2" --seed 42 --gpu 0
  step "roll_$1" flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
    --rollout-id "post_rl_v3_extra_$1" --resume
  step "refine_$1" flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
    --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$S1" --student2-adapter "$A2" \
    --level1-attempts 1 --workers 4 --gpus 0,1
  step "eval_$1" $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/$1" --limit $N
  step "boot_$1" $PY scripts/bootstrap_pair.py --truth "$GT" --a "$LCS/rollouts.jsonl" --b "$D/rollouts.jsonl" \
    --labels "v3 LCS,$1" --workers 8 --output "$OUT/analysis/bootstrap_lcs_vs_$1.json"
}
echo "v3 extra -> $OUT ($(date))"
step prep_updates $PY scripts/prepare_policy_updates.py "$V3"/grpo_train/s1_seed*/s2_sample*/rollouts.jsonl \
  --extra-rollouts "${EXTRA[@]}" --output-dir "$OUT/updates" --min-group-size 2 --config "$TRAIN_CFG" --rescore
( step grpo_student2 grpo student2 0 "$SFT2" ) & S2=$!
step grpo_student1 grpo student1 1 "$SFT1"
wait "$S2"

mkdir -p "$OUT/new_s1_new_s2"
step s1_new_s1_new_s2 $PY scripts/run_student_inference_2gpu.py student1 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --output "$OUT/new_s1_new_s2/student1.jsonl" --resume --adapter "$A1"
validate new_s1_new_s2 "$A1"
step boot_timedist $PY scripts/bootstrap_pair.py --truth "$GT" --a "$V3/timedist/new_s1_new_s2/rollouts.jsonl" \
  --b "$OUT/new_s1_new_s2/rollouts.jsonl" --labels "timedist,extra" --workers 8 \
  --output "$OUT/analysis/bootstrap_timedist_vs_extra.json"
echo "v3 extra finished ($(date))"
}
main "$@"; exit $?
