#!/usr/bin/env bash
# The overlap run (scripts/run_v3_overlap.sh) with Student2 writing the first departure as a clock time
# (configs/framework_grpo_train_v3dep.yaml; adapter of configs/student2_v3dep_sft.yaml), each Student2
# value trained with its own variable's advantage (rewards.student2_credit: per_variable), train
# candidates at temperature 0.7, and days that may start away from home.
# Steps: train candidates (2 Student1 seeds x 2 Student2 samples) -> extra candidates (TRIES=5) ->
# Student1 distribution weights measured again for individual : distribution = 50 : 50 -> GRPO of both
# Students from the SFT adapters -> validation (new Student1 + new Student2), compared with timedist;
# then the SFT adapters on validation (the departure format before RL), compared with v3 Pre-RL.
# Every step leaves v3/dep/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_dep.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -euo pipefail
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; OUT="$V3/dep"; CANDS="$OUT/grpo_train"; EXTRA_DIR="$OUT/grpo_train_extra"
BASE_CFG=configs/framework_grpo_train_v3dep.yaml; TRAIN_CFG="$OUT/train_config.yaml"; CFG=configs/framework_v3dep_validation.yaml
N=2653; N_TRAIN=18574; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3dep_sft/final"
A1="$OUT/grpo/student1/final"; A2="$OUT/grpo/student2/final"
STATE="$OUT/state"; LOGS="$OUT/logs"; LOCK="$V3/.rollout.lock"
rm -f "$STATE/FAILED"; mkdir -p "$STATE" "$LOGS" "$OUT/updates" "$OUT/analysis" "$CANDS"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
grep -q "^  temperature: 0.7$" "$BASE_CFG" && grep -q "^  student2_credit: per_variable$" "$BASE_CFG" \
  && grep -q "^  student2_time_format: depart$" "$BASE_CFG" "$CFG" || { echo "unexpected settings"; exit 2; }
[ -e "$SFT2/adapter_model.safetensors" ] || { echo "no Student2 SFT adapter: $SFT2"; exit 2; }
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$STATE/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$LOGS/$name.log" 2>&1 || { echo "FAILED $name: $LOGS/$name.log"; touch "$STATE/FAILED"; return 1; }
  touch "$STATE/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
s1() { $PY scripts/run_student_inference_2gpu.py student1 --config "$BASE_CFG" --gpus "$1" --batch-size 32 \
         --limit "$N_TRAIN" --seed "$2" --output "$3" --resume; }
s2() { $PY scripts/run_student_inference_2gpu.py student2 --config "$BASE_CFG" --gpus "$1" --batch-size 32 \
         --limit "$N_TRAIN" --seed "$2" --student1-input "$3" --output "$4" --resume; }
roll() { flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$BASE_CFG" --student1 "$1" --student2 "$2" \
           --output "$3" --limit "$N_TRAIN" --workers 16 --rollout-id "$4" --resume; }
lane() {  # gpu seed sample
  local dir="$CANDS/s1_seed$2"; mkdir -p "$dir/s2_sample$3"
  if [ "$3" = 1 ]; then step "cand_s1_$2" s1 "$1" "$2" "$dir/student1.jsonl" || return 1
  else while [ ! -e "$STATE/cand_s1_$2.done" ]; do [ -e "$STATE/FAILED" ] && return 1; sleep 30; done; fi
  step "cand_s2_$2_$3" s2 "$1" "$(($2 * 100 + $3))" "$dir/student1.jsonl" "$dir/s2_sample$3/student2.jsonl" || return 1
  step "cand_roll_$2_$3" roll "$dir/student1.jsonl" "$dir/s2_sample$3/student2.jsonl" \
    "$dir/s2_sample$3/rollouts.jsonl" "train_dep_s1-$2_s2-$3"
}
grpo() {  # student gpu sft-adapter
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$OUT/updates/$1_updates.jsonl" \
    --adapter "$3" --output "$OUT/grpo/$1" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/$1"/checkpoint-*/optimizer.pt
}
weights() {  # the Student1 distribution weights for 50 : 50 with the new activity score
  $PY scripts/measure_distribution_weights.py "${ROLLS[@]}" --config "$BASE_CFG" > "$OUT/weights_measure.json"
  $PY - "$OUT/weights_measure.json" "$BASE_CFG" "$TRAIN_CFG" <<'PY'
import json, re, sys
weights = json.load(open(sys.argv[1]))["weights"]
text = open(sys.argv[2]).read()
for name in ("sequence", "activity_count"):
    text, count = re.subn(rf"^    {name}: [0-9.]+$", f"    {name}: {weights[name]:.2f}", text, flags=re.M)
    assert count == 1, name
open(sys.argv[3], "w").write(text)
print({name: round(weights[name], 2) for name in ("sequence", "activity_count")})
PY
}
echo "v3 dep -> $OUT ($(date))"

# 1. Train candidates at temperature 0.7: four lanes, two per GPU.
lane 0 42 1 & P1=$!; lane 0 42 2 & P2=$!; lane 1 43 1 & P3=$!; lane 1 43 2 & P4=$!
for p in $P1 $P2 $P3 $P4; do wait "$p" || true; done
[ -e "$STATE/FAILED" ] && return 1
ROLLS=("$CANDS"/s1_seed*/s2_sample*/rollouts.jsonl)

# 2. Candidates drawn again while they agree (Student1: activity sequence; Student2: departure half hour).
step extra_candidates env EXTRA_TRAIN="$CANDS" EXTRA_OUT="$EXTRA_DIR" EXTRA_CFG="$BASE_CFG" TRIES=5 \
  bash scripts/run_v3_extra_candidates.sh
EXTRA=("$EXTRA_DIR"/A/s2_sample*/rollouts.jsonl "$EXTRA_DIR"/B/*/rollouts.jsonl)

# 3. Weights, updates, GRPO.
step weights weights
step prep_updates $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" --extra-rollouts "${EXTRA[@]}" \
  --output-dir "$OUT/updates" --min-group-size 2 --config "$TRAIN_CFG" --rescore
( step grpo_student2 grpo student2 0 "$SFT2" ) & S2=$!
step grpo_student1 grpo student1 1 "$SFT1"
wait "$S2"
[ -e "$STATE/grpo_student2.done" ] || return 1

# 4. Validation at temperature 0.7.
D="$OUT/new_s1_new_s2"; mkdir -p "$D"
step val_s1 $PY scripts/run_student_inference_2gpu.py student1 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --output "$D/student1.jsonl" --resume --adapter "$A1"
step val_s2 $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" --resume --adapter "$A2"
step val_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" --seed 42 --gpu 0
step val_roll flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
  --rollout-id post_rl_v3_dep --resume
step val_refine flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
  --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$A1" --student2-adapter "$A2" \
  --level1-attempts 1 --workers 4 --gpus 0,1
step val_eval $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/new_s1_new_s2" --limit $N
step boot_timedist $PY scripts/bootstrap_pair.py --truth "$GT" --a "$V3/timedist/new_s1_new_s2/rollouts.jsonl" \
  --b "$D/rollouts.jsonl" --labels "timedist,dep" --workers 8 --output "$OUT/analysis/bootstrap_timedist_vs_dep.json"

# 5. The SFT adapters on validation: the departure format before RL, against the v3 Pre-RL.
# The same Student1 outputs as the v3 Pre-RL; the repair step may replace some of them in this copy.
D="$OUT/pre_rl"; mkdir -p "$D"
[ -e "$D/student1.jsonl" ] || cp "$V3/pre_rl_validation/student1.jsonl" "$D/student1.jsonl"
step pre_s2 $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
  --limit "$N" --seed 42 --student1-input "$D/student1.jsonl" --output "$D/student2.jsonl" \
  --resume --adapter "$SFT2"
step pre_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --student1-adapter "$SFT1" --student2-adapter "$SFT2" --seed 42 --gpu 0
step pre_roll flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --output "$D/rollouts_initial.jsonl" --limit "$N" --workers 16 \
  --rollout-id pre_rl_v3_dep --resume
step pre_refine flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
  --input "$D/rollouts_initial.jsonl" --output "$D/rollouts.jsonl" --student1-adapter "$SFT1" --student2-adapter "$SFT2" \
  --level1-attempts 1 --workers 4 --gpus 0,1
step pre_eval $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$D/student1.jsonl" \
  --student2 "$D/student2.jsonl" --rollouts "$D/rollouts.jsonl" --output-dir "$OUT/analysis/pre_rl" --limit $N
step boot_pre_rl $PY scripts/bootstrap_pair.py --truth "$GT" --a "$V3/pre_rl_validation/rollouts.jsonl" \
  --b "$D/rollouts.jsonl" --labels "pre_rl,pre_rl_dep" --workers 8 --output "$OUT/analysis/bootstrap_pre_rl_vs_dep.json"
echo "v3 dep finished ($(date))"
}
main "$@"; exit $?
