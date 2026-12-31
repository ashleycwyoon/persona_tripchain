#!/usr/bin/env bash
# Round 3 of scripts/run_v3_two_rounds.sh, whose round 1 pushed the shares past the survey and round 2
# past it on the other side. Both Students are trained again from the SFT adapters on the same candidates:
#   Student1: the round 1 rewards with the distribution weights x S1_SCALE, no gap added.
#   Student2: the round 1 rewards plus GAP_STEP of the gap round 1 left (the round 2 sample).
# Then validation, compared with dep and round 2.
# Every step leaves v3/round3/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_round3.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -uo pipefail

# main reads the whole file before running, so editing the script cannot change a running job.
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; DEP="$V3/dep"; R1="$V3/round1"; R2="$V3/round2"
TRAIN_CFG="$R1/train_config.yaml"; CFG=configs/framework_v3dep_validation.yaml
S1_SCALE="${S1_SCALE:-0.7}"; GAP_STEP="${GAP_STEP:-0.3333}"; N=2653; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
SFT1="$RUNS/runs/student1_v3_sft/final"; SFT2="$RUNS/runs/student2_v3dep_sft/final"; LOCK="$V3/.rollout.lock"
export INFERENCE_CPU_THREADS="${INFERENCE_CPU_THREADS:-4}" PYTHONUNBUFFERED=1
ROLLS=("$DEP"/grpo_train/s1_seed*/s2_sample*/rollouts.jsonl)
[ "${#ROLLS[@]}" = 4 ] && [ -e "${ROLLS[0]}" ] || { echo "expected the 4 dep candidate files"; exit 2; }
for adapter in "$SFT1" "$SFT2"; do
  [ -e "$adapter/adapter_model.safetensors" ] || { echo "no SFT adapter: $adapter"; exit 2; }
done
curl -sf -m 10 localhost:8989/health > /dev/null || { echo "GraphHopper is not running (scripts/start_graphhopper.sh)"; exit 2; }

step() {
  local name="$1"; shift
  [ -e "$OUT/state/$name.done" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date +%m-%d\ %H:%M)] start $name"
  "$@" > "$OUT/logs/$name.log" 2>&1 || { echo "FAILED $name: $OUT/logs/$name.log"; touch "$OUT/state/FAILED"; return 1; }
  touch "$OUT/state/$name.done"; echo "[$(date +%m-%d\ %H:%M)] done  $name"
}
grpo() {  # student gpu sft-adapter
  CUDA_VISIBLE_DEVICES="$2" $PY scripts/train_group_relative.py --updates "$OUT/updates/$1_updates.jsonl" \
    --adapter "$3" --output "$OUT/grpo/$1" --epochs 1.0 --max-steps -1 --learning-rate 1e-5 \
    --reference-penalty 0.02 --save-steps 0 --batch-size 2 --grad-accum 16 \
  && rm -f "$OUT/grpo/$1"/checkpoint-*/optimizer.pt
}
train() {  # both Students at once, one per GPU
  ( step grpo_student2 grpo student2 0 "$SFT2" ) & local s2=$!
  step grpo_student1 grpo student1 1 "$SFT1"
  wait "$s2"
  [ -e "$OUT/state/grpo_student1.done" ] && [ -e "$OUT/state/grpo_student2.done" ]
}
scaled_config() {  # the round 1 config with the Student1 distribution weights x S1_SCALE
  $PY - "$TRAIN_CFG" "$OUT/train_config_s1.yaml" "$S1_SCALE" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
for name in ("sequence", "activity_count"):
    pattern = rf"^    {name}: ([0-9.]+)$"
    assert len(re.findall(pattern, text, flags=re.M)) == 1, name
    text = re.sub(pattern, lambda m: f"    {name}: {float(m[1]) * float(sys.argv[3]):.3f}", text, flags=re.M)
    print(name, re.findall(pattern, text, flags=re.M)[0])
open(sys.argv[2], "w").write(text)
PY
}
take_updates() {  # each Student's records from its own scoring
  mv "$OUT/updates_s1/student1_updates.jsonl" "$OUT/updates/student1_updates.jsonl" \
    && mv "$OUT/updates_s2/student2_updates.jsonl" "$OUT/updates/student2_updates.jsonl" \
    && rm -r "$OUT/updates_s1" "$OUT/updates_s2"
}
validate() {  # label, earlier rollouts, earlier label
  local d="$OUT/new_s1_new_s2" a1="$OUT/grpo/student1/final" a2="$OUT/grpo/student2/final"; mkdir -p "$d"
  step val_s1 $PY scripts/run_student_inference_2gpu.py student1 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$N" --seed 42 --output "$d/student1.jsonl" --resume --adapter "$a1" || return 1
  step val_s2 $PY scripts/run_student_inference_2gpu.py student2 --config "$CFG" --gpus 0,1 --batch-size 32 \
    --limit "$N" --seed 42 --student1-input "$d/student1.jsonl" --output "$d/student2.jsonl" --resume --adapter "$a2" || return 1
  step val_repair $PY scripts/repair_student2_failures.py --config "$CFG" --student1 "$d/student1.jsonl" \
    --student2 "$d/student2.jsonl" --student1-adapter "$a1" --student2-adapter "$a2" --seed 42 --gpu 0 || return 1
  step val_roll flock "$LOCK" $PY scripts/run_rollouts_parallel.py --config "$CFG" --student1 "$d/student1.jsonl" \
    --student2 "$d/student2.jsonl" --output "$d/rollouts_initial.jsonl" --limit "$N" --workers 16 \
    --rollout-id "post_rl_v3_$1" --resume || return 1
  step val_refine flock "$LOCK" $PY scripts/refine_infeasible.py --config "$CFG" \
    --input "$d/rollouts_initial.jsonl" --output "$d/rollouts.jsonl" --student1-adapter "$a1" --student2-adapter "$a2" \
    --level1-attempts 1 --workers 4 --gpus 0,1 || return 1
  step val_eval $PY scripts/evaluate_population.py --ground-truth "$GT" --student1 "$d/student1.jsonl" \
    --student2 "$d/student2.jsonl" --rollouts "$d/rollouts.jsonl" --output-dir "$OUT/analysis/new_s1_new_s2" --limit "$N" || return 1
  step "boot_$3" $PY scripts/bootstrap_pair.py --truth "$GT" --a "$2" --b "$d/rollouts.jsonl" \
    --labels "$3,$1" --workers 8 --output "$OUT/analysis/bootstrap_$3_vs_$1.json"
}

OUT="$V3/round3"; mkdir -p "$OUT/state" "$OUT/logs" "$OUT/updates" "$OUT/analysis"; rm -f "$OUT/state/FAILED"
echo "round 3 -> $OUT ($(date))"
[ -e "$TRAIN_CFG" ] && [ -e "$R2/sample/rollouts.jsonl" ] || { echo "run both rounds of scripts/run_v3_two_rounds.sh first"; exit 2; }
step scaled_config scaled_config || return 1
step prep_student1 $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" --output-dir "$OUT/updates_s1" \
  --min-group-size 2 --config "$OUT/train_config_s1.yaml" --rescore || return 1
step prep_student2 $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" --output-dir "$OUT/updates_s2" \
  --calibration-rollouts "$R2/sample/rollouts.jsonl" --calibration-step "$GAP_STEP" \
  --min-group-size 2 --config "$TRAIN_CFG" --rescore || return 1
step take_updates take_updates || return 1
train || return 1
validate round3 "$DEP/new_s1_new_s2/rollouts.jsonl" dep || return 1
step boot_round2 $PY scripts/bootstrap_pair.py --truth "$GT" --a "$R2/new_s1_new_s2/rollouts.jsonl" \
  --b "$OUT/new_s1_new_s2/rollouts.jsonl" --labels "round2,round3" --workers 8 \
  --output "$OUT/analysis/bootstrap_round2_vs_round3.json" || return 1
echo "round 3 finished ($(date))"
}
main "$@"; exit $?
