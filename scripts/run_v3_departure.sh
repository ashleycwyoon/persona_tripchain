#!/usr/bin/env bash
# v3 with a larger first-departure distribution weight for Student2 (0.44 -> 0.88,
# configs/framework_grpo_train_v3_departure.yaml). Everything else is the v3 LCS run
# (scripts/run_v3.sh): the same train rollouts re-scored, Student2 GRPO from the v3 SFT adapter,
# then validation with the v3 LCS Student1 outputs unchanged, so only Student2 differs.
# Every step leaves v3/departure/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_departure.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; OUT="$V3/departure"; LCS="$V3/lcs/post_rl_validation"; D="$OUT/post_rl_validation"
TRAIN_CFG=configs/framework_grpo_train_v3_departure.yaml; CFG=configs/framework_v3_validation.yaml
N=2653; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT2="$RUNS/runs/student2_v3_sft/final"; A1="$V3/lcs/grpo/student1/final"; A2="$OUT/grpo/student2/final"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/updates" "$D" "$OUT/analysis"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
grep -q "^    first_departure: 0.88$" "$TRAIN_CFG" || { echo "$TRAIN_CFG: unexpected departure weight"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
grpo() {
  CUDA_VISIBLE_DEVICES=0 $PY scripts/train_group_relative.py --updates "$OUT/updates/student2_updates.jsonl" \
    --adapter "$SFT2" --output "$OUT/grpo/student2" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/student2"/checkpoint-*/optimizer.pt
}
echo "v3 departure -> $OUT ($(date))"
step prep_updates $PY scripts/prepare_policy_updates.py "$V3"/grpo_train/s1_seed*/s2_sample*/rollouts.jsonl \
  --output-dir "$OUT/updates" --min-group-size 2 --config "$TRAIN_CFG" --rescore
step grpo_student2 grpo

# The Student1 outputs of the v3 LCS validation before its repair step are not kept, so this
# starts from the repaired ones; people whose Student2 output fails here get a new Student1 output.
[ -e "$D/student1.jsonl" ] || cp "$LCS/student1.jsonl" "$D/student1.jsonl"
step post_s2 $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" --resume --adapter "$A2"
step post_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0
step roll_post flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
  --rollout-id post_rl_v3_departure --resume
step refine_post flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
  --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
  --level1-attempts 1 --workers 4 --gpus 0,1
step eval_post $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/post_rl_validation" --limit $N
step boot_lcs_vs_departure $PY scripts/bootstrap_pair.py --truth "$GT" --a "$LCS/rollouts.jsonl" --b "$D/rollouts.jsonl" \
  --labels "departure 0.44,departure 0.88" --workers 8 --output "$OUT/analysis/bootstrap_lcs_vs_departure.json"
echo "v3 departure finished ($(date))"
}
main "$@"; exit $?
