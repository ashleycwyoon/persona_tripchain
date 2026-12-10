#!/usr/bin/env bash
# The dep run (scripts/run_v3_dep.sh) with each train person's ground truth as one more candidate,
# as in LUFFY (Yan et al. 2025): the SFT targets join as an extra Student1 branch, and in that branch
# the Student2 target sits next to two policy samples for the same prompt (scripts/build_gt_candidates.py).
# The branch is scored like the others and left out of the generated share Q (--extra-rollouts).
# Reuses the dep train candidates and train config; only the ground-truth branch is new.
# Every step leaves v3/gtcand/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_gtcand.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; DEP="$V3/dep"; OUT="$V3/gtcand"; GTB="$OUT/gt_branch"
BASE_CFG=configs/framework_grpo_train_v3dep.yaml; TRAIN_CFG="$DEP/train_config.yaml"; CFG=configs/framework_v3dep_validation.yaml
N=2653; N_TRAIN=18574; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3dep_sft/final"
A1="$OUT/grpo/student1/final"; A2="$OUT/grpo/student2/final"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/updates" "$OUT/analysis" "$GTB"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
ROLLS=("$DEP"/grpo_train/s1_seed*/s2_sample*/rollouts.jsonl)
[ "${#ROLLS[@]}" = 4 ] || { echo "expected the 4 dep candidate files"; exit 2; }
[ -e "$DEP/state/prep_updates.done" ] || { echo "dep candidates are not finished"; exit 2; }
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
roll() { flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$BASE_CFG" --student1 "$GTB/student1.jsonl" \
           --student2 "$1" --output "$2" --limit "$N_TRAIN" --workers 16 --rollout-id "$3" --resume; }
sample() {  # gpu sample: the policy's own Student2 answers to the ground-truth Student1 prompt
  mkdir -p "$GTB/s2_sample$2"
  step "gt_s2_$2" $PY scripts/run_student_inference_2gpu.py student2 --config "$BASE_CFG" --gpus "$1" --batch-size 32 \
    --limit "$N_TRAIN" --seed "$((9900 + $2))" --student1-input "$GTB/student1.jsonl" \
    --output "$GTB/s2_sample$2/student2.jsonl" --resume || return 1
  step "gt_roll_$2" roll "$GTB/s2_sample$2/student2.jsonl" "$GTB/s2_sample$2/rollouts.jsonl" "train_gtc_s2-$2"
}
grpo() {  # student gpu sft-adapter
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$OUT/updates/$1_updates.jsonl" \
    --adapter "$3" --output "$OUT/grpo/$1" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/$1"/checkpoint-*/optimizer.pt
}
echo "v3 gtcand -> $OUT ($(date))"

# 1. Ground-truth branch: SFT targets, the ground-truth Student2 rollout, two policy samples per prompt.
step build_gt $PY scripts/build_gt_candidates.py --policy-student1 "$DEP/grpo_train/s1_seed42/student1.jsonl" \
  --sft-student1 "$DATA/processed_v3ctxt/sft/student1_residence/train.jsonl" \
  --sft-student2 "$DATA/processed_v3dep/sft/student2_tripmode/train.jsonl" --output-dir "$GTB"
step gt_roll_gt roll "$GTB/gt/student2.jsonl" "$GTB/gt/rollouts.jsonl" train_gtc_gt & G=$!
sample 0 1 & P1=$!; sample 1 2 & P2=$!
for p in $G $P1 $P2; do wait "$p" || true; done
[ -e "$STATE/FAILED" ] && return 1

# 2. Updates and GRPO from the SFT adapters.
step prep_updates $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" \
  --extra-rollouts "$GTB/gt/rollouts.jsonl" "$GTB"/s2_sample*/rollouts.jsonl \
  --output-dir "$OUT/updates" --min-group-size 2 --config "$TRAIN_CFG" --rescore
( step grpo_student2 grpo student2 0 "$SFT2" ) & S2=$!
step grpo_student1 grpo student1 1 "$SFT1"
wait "$S2"
[ -e "$STATE/grpo_student2.done" ] || return 1

# 3. Validation at temperature 0.7, compared with dep.
D="$OUT/new_s1_new_s2"; mkdir -p "$D"
step val_s1 $PY scripts/run_student_inference_2gpu.py student1 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --output "$D/student1.jsonl" --resume --adapter "$A1"
step val_s2 $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" --resume --adapter "$A2"
step val_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0
step val_roll flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
  --rollout-id post_rl_v3_gtcand --resume
step val_refine flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
  --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
  --level1-attempts 1 --workers 4 --gpus 0,1
step val_eval $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/new_s1_new_s2" --limit $N
step boot_dep $PY scripts/bootstrap_pair.py --truth "$GT" --a "$DEP/new_s1_new_s2/rollouts.jsonl" \
  --b "$D/rollouts.jsonl" --labels "dep,gtcand" --workers 8 --output "$OUT/analysis/bootstrap_dep_vs_gtcand.json"
echo "v3 gtcand finished ($(date))"
}
main "$@"; exit $?
