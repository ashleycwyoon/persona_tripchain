#!/usr/bin/env bash
# v3 run: days as surveyed (no short round-trip merge), simulator travel times calibrated to the
# survey, a per-person first-departure reward, and the activity-sequence reward tested as LCS F1
# against METEOR.
# 0. Data (before this script): scripts/rebuild_ground_truth_v2.py --out-dir processed_v3,
#    scripts/build_v3.py inputs / Teacher / labels, scripts/build_sft_v2ctxt.py -> processed_v3ctxt;
#    scripts/calibrate_travel_time.py -> graphhopper.travel_time_calibration in the v3 configs.
# 1. SFT of both Students on processed_v3ctxt.
# 2. Train rollouts (2 Student1 seeds x 2 Student2 samples, all train people) and Pre-RL validation.
#    Stops here unless RUN_GRPO=1: the distribution weights in the train configs are measured on
#    these rollouts first (scripts/measure_distribution_weights.py).
# 3. GRPO: Student2 (GPU 0); Student1 with the LCS F1 sequence reward, then Student1 with METEOR
#    (GPU 1; configs/framework_grpo_train_v3.yaml and ..._v3_meteor.yaml, same rollouts re-scored).
# 4. Validation of LCS-Student1 + Student2 and METEOR-Student1 + Student2, paired bootstraps
#    against Pre-RL and against each other, sequence scores, figures.
# Every step leaves v3/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3.sh ; RUN_GRPO=1 bash scripts/run_v3.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
OUT="$RUNS/v3"; MS="$OUT/s1_multiseed"
TRAIN_CFG=configs/framework_grpo_train_v3.yaml; METEOR_CFG=configs/framework_grpo_train_v3_meteor.yaml
CFG=configs/framework_v3_validation.yaml
N=2653; N_TRAIN=18574; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3_sft/final"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$OUT/.rollout.lock"; PRE="$OUT/pre_rl_validation"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$PRE" "$MS" "$OUT/analysis"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
for cfg in "$TRAIN_CFG" "$METEOR_CFG" "$CFG"; do
  grep -q "travel_time_calibration:" "$cfg" || { echo "$cfg has no travel-time calibration"; exit 2; }
  grep -q "processed_v3/" "$cfg" || { echo "$cfg is not on processed_v3"; exit 2; }
done
[ -e "$DATA/processed_v3ctxt/sft/student1_residence/train.jsonl" ] || { echo "missing processed_v3ctxt SFT data"; exit 2; }

step() {
  local name="$1"; shift
  # <name>.running: the step was started outside this script; wait for its <name>.done.
  [ -e "$STATE/$name.running" ] && { echo "[wait] $name"; wait_for "$name" || return 1; }
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
wait_for() { while [ ! -e "$STATE/$1.done" ]; do [ -e "$STATE/FAILED" ] && return 1; sleep 30; done; }
s1() { $PY scripts/run_student_inference_2gpu.py student1 --config "$1" --gpus "$2" --batch-size 32 \
         --limit "$3" --seed "$4" --output "$5" --resume "${@:6}"; }
s2() { $PY scripts/run_student_inference_2gpu.py student2 --config "$1" --gpus "$2" --batch-size 32 \
         --limit "$3" --seed "$4" --student1-input "$5" --output "$6" --resume "${@:7}"; }
roll() { flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$1" --student1 "$2" --student2 "$3" \
           --output "$4" --limit "$5" --workers 16 --rollout-id "$6" --resume; }
evaluate() {  # directory name
  step "eval_$2" $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$1/student1.jsonl" \
    --student2 "$1/student2.jsonl" --rollouts "$1/rollouts.jsonl" --output-dir "$OUT/analysis/$2" --limit $N
}
echo "v3 -> $OUT ($(date))"

# 1-2. SFT, train rollouts (4 inference lanes) and Pre-RL validation.
branch_s2() {  # gpu seed sample
  local dir="$OUT/grpo_train/s1_seed$2"; mkdir -p "$dir/s2_sample$3"
  wait_for "train_s1_$2"; wait_for sft_s2
  step "train_s2_$2_$3" s2 "$TRAIN_CFG" "$1" "$N_TRAIN" "$(($2 * 100 + $3))" "$dir/student1.jsonl" "$dir/s2_sample$3/student2.jsonl"
  step "roll_train_$2_$3" roll "$TRAIN_CFG" "$dir/student1.jsonl" "$dir/s2_sample$3/student2.jsonl" \
    "$dir/s2_sample$3/rollouts.jsonl" "$N_TRAIN" "train_s1-$2_s2-$3"
}
lane0() { step sft_s1 $PY scripts/train_student1.py --config configs/student1_v3_sft.yaml --gpu 0
          mkdir -p "$OUT/grpo_train/s1_seed42"
          step train_s1_42 s1 "$TRAIN_CFG" 0 "$N_TRAIN" 42 "$OUT/grpo_train/s1_seed42/student1.jsonl"; branch_s2 0 42 1; }
lane0b() { branch_s2 0 42 2; }
lane1() { step sft_s2 $PY scripts/train_student2_tripmode.py --config configs/student2_v3_sft.yaml --gpu 1
          wait_for sft_s1; mkdir -p "$OUT/grpo_train/s1_seed43"
          step train_s1_43 s1 "$TRAIN_CFG" 1 "$N_TRAIN" 43 "$OUT/grpo_train/s1_seed43/student1.jsonl"; branch_s2 1 43 1; }
lane1b() { branch_s2 1 43 2; }
lane_pre() {
  wait_for sft_s1; step pre_s1 s1 "$CFG" 0 "$N" 42 "$PRE/student1.jsonl"
  for seed in 43 44; do step "pre_ms_$seed" s1 "$CFG" 0 "$N" "$seed" "$MS/pre_seed$seed.jsonl"; done
  wait_for sft_s2; step pre_s2 s2 "$CFG" 0 "$N" 42 "$PRE/student1.jsonl" "$PRE/student2.jsonl"
  step pre_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$PRE/student1.jsonl" \
    --student2 "$PRE/student2.jsonl" --seed 42 --gpu 0
  step roll_pre roll "$CFG" "$PRE/student1.jsonl" "$PRE/student2.jsonl" "$PRE/rollouts_initial.jsonl" "$N" pre_rl_v3
  step refine_pre flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" --input "$PRE/rollouts_initial.jsonl" \
    --output "$PRE/rollouts.jsonl" --level1-attempts 1 --workers 4 --gpus 0,1
  evaluate "$PRE" pre_rl_validation
}
lane0 & P1=$!; lane0b & P2=$!; lane1 & P3=$!; lane1b & P4=$!; lane_pre & P5=$!
for p in $P1 $P2 $P3 $P4 $P5; do wait "$p"; done
[ "${RUN_GRPO:-0}" = 1 ] || { echo "v3 stopped before GRPO ($(date)); RUN_GRPO=1 to continue"; exit 0; }

# 3. Updates and GRPO. The METEOR updates re-score the same rollouts.
ROLLS=("$OUT"/grpo_train/s1_seed*/s2_sample*/rollouts.jsonl)
grpo() {  # student gpu sft-adapter updates-dir output-dir
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$4/$1_updates.jsonl" \
    --adapter "$3" --output "$5" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$5"/checkpoint-*/optimizer.pt
}
mkdir -p "$OUT/lcs/updates" "$OUT/meteor/updates"
step prep_updates $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" \
  --output-dir "$OUT/lcs/updates" --min-group-size 2 --config "$TRAIN_CFG" --rescore
step prep_updates_meteor $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" \
  --output-dir "$OUT/meteor/updates" --min-group-size 2 --config "$METEOR_CFG" --rescore
A2="$OUT/lcs/grpo/student2/final"
( step grpo_student2 grpo student2 0 "$SFT2" "$OUT/lcs/updates" "$OUT/lcs/grpo/student2" ) & S2=$!
step grpo_student1_lcs grpo student1 1 "$SFT1" "$OUT/lcs/updates" "$OUT/lcs/grpo/student1"
step grpo_student1_meteor grpo student1 1 "$SFT1" "$OUT/meteor/updates" "$OUT/meteor/grpo/student1"
wait "$S2"

# 4. Validation of both Student1 variants with the same Student2.
for run in lcs meteor; do
  A1="$OUT/$run/grpo/student1/final"; D="$OUT/$run/post_rl_validation"; mkdir -p "$D"
  step "post_s1_$run" s1 "$CFG" 0,1 "$N" 42 "$D/student1.jsonl" --adapter "$A1"
  ( step "ms_43_$run" s1 "$CFG" 1 "$N" 43 "$MS/${run}_seed43.jsonl" --adapter "$A1" \
    && step "ms_44_$run" s1 "$CFG" 1 "$N" 44 "$MS/${run}_seed44.jsonl" --adapter "$A1" ) & SEEDS=$!
  step "post_s2_$run" s2 "$CFG" 0 "$N" 42 "$D/student1.jsonl" "$D/student2.jsonl" --adapter "$A2"
  wait "$SEEDS"
  step "post_repair_$run" $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
    --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0
  step "roll_post_$run" roll "$CFG" "$D/student1.jsonl" "$D/student2.jsonl" "$D/rollouts_initial.jsonl" "$N" "post_rl_v3_$run"
  step "refine_post_$run" flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
    --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
    --level1-attempts 1 --workers 4 --gpus 0,1
  evaluate "$D" "post_rl_validation_$run"
  step "boot_pre_vs_$run" $PY scripts/bootstrap_pair.py --truth "$GT" --a "$PRE/rollouts.jsonl" --b "$D/rollouts.jsonl" \
    --labels "Pre-RL,$run" --workers 8 --output "$OUT/analysis/bootstrap_pre_vs_$run.json"
done
step boot_lcs_vs_meteor $PY scripts/bootstrap_pair.py --truth "$GT" --a "$OUT/lcs/post_rl_validation/rollouts.jsonl" \
  --b "$OUT/meteor/post_rl_validation/rollouts.jsonl" --labels "LCS,METEOR" --workers 8 \
  --output "$OUT/analysis/bootstrap_lcs_vs_meteor.json"
step sequence_scores $PY scripts/score_sequences.py --config "$CFG" --reference "LCS F1 reward" \
  --model "Pre-RL=$PRE/student1.jsonl,$MS/pre_seed43.jsonl,$MS/pre_seed44.jsonl" \
  --model "LCS F1 reward=$OUT/lcs/post_rl_validation/student1.jsonl,$MS/lcs_seed43.jsonl,$MS/lcs_seed44.jsonl" \
  --model "METEOR reward=$OUT/meteor/post_rl_validation/student1.jsonl,$MS/meteor_seed43.jsonl,$MS/meteor_seed44.jsonl" \
  --output "$OUT/analysis/sequence_scores_validation.json"
step figures_validation $PY scripts/visualize_population.py --config "$CFG" \
  --sft-dir "$DATA/processed_v3ctxt/sft" --output "$OUT/analysis/distributions_validation" \
  --population "Pre-RL=$PRE/rollouts.jsonl" \
  --population "LCS F1 reward=$OUT/lcs/post_rl_validation/rollouts.jsonl" \
  --population "METEOR reward=$OUT/meteor/post_rl_validation/rollouts.jsonl"
echo "v3 finished ($(date))"
}
main "$@"; exit $?
