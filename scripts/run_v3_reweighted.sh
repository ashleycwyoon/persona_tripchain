#!/usr/bin/env bash
# GRPO of both Students from the SFT adapters on the dep train candidates, with the distribution weights
# set by one rule: the individual reward keeps S1_SHARE (Student1) and S2_SHARE (Student2) of the
# variance of the advantage. Student1's two terms get the same spread; the relative weights of Student2's
# terms are those of configs/framework_grpo_train_v3dep.yaml. Then validation, compared with dep and
# round 2 of scripts/run_v3_two_rounds.sh.
# Every step leaves v3/reweighted/state/<name>.done; re-running skips finished steps.
# Usage: bash scripts/run_v3_reweighted.sh
# Needs GPUs 0 and 1 and GraphHopper. Environment: PYTHON, DATA_HOME, OUTPUT_HOME, HF_HUB_CACHE.
set -uo pipefail

# main reads the whole file before running, so editing the script cannot change a running job.
main() {
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RUNS="${OUTPUT_HOME:-$HOME/outputs}/tripchain_1030"; DATA="${DATA_HOME:-$HOME/data}/tripchain_1030"
V3="$RUNS/v3"; DEP="$V3/dep"; R2="$V3/round2"
BASE_CFG=configs/framework_grpo_train_v3dep.yaml; OUT="$V3/reweighted"; TRAIN_CFG="$OUT/train_config.yaml"; CFG=configs/framework_v3dep_validation.yaml
S1_SHARE="${S1_SHARE:-0.7}"; S2_SHARE="${S2_SHARE:-0.5}"; N=2653; GT=$DATA/processed_v3/validation/ground_truth_tripmode.jsonl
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
set_shares() {  # scales each Student's distribution weights to its individual share
  local measure="$PY scripts/measure_distribution_weights.py ${ROLLS[*]} --weights-from-config --config"
  $measure "$BASE_CFG" > "$OUT/weights_measure.json" || return 1
  $PY - equal "$OUT/weights_measure.json" "$BASE_CFG" "$OUT/equal_spread.yaml" <<<"$EDIT" || return 1
  $measure "$OUT/equal_spread.yaml" > "$OUT/shares_before.json" || return 1
  $PY - share "$OUT/shares_before.json" "$OUT/equal_spread.yaml" "$TRAIN_CFG" "$S1_SHARE" "$S2_SHARE" <<<"$EDIT" || return 1
  $measure "$TRAIN_CFG" > "$OUT/shares_after.json" || return 1
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print('after', d['individual_share'], d['configured_weights'])" "$OUT/shares_after.json"
}
read -r -d '' EDIT <<'PY' || true
import json, math, re, sys
kind, measured, source, output = sys.argv[1:5]
measured = json.load(open(measured))
text = open(source).read()
# Only the distribution block: rewards.weights has a trip_mode of its own.
start = text.index("\n  distribution:")
end = re.compile(r"^  \w", re.M).search(text, start + len("\n  distribution:")).start()
block = text[start:end]
def put(name, change):
    global block
    block, count = re.subn(
        rf"^    {name}: ([0-9.]+)$", lambda m: f"    {name}: {change(float(m[1])):.3f}", block, flags=re.M
    )
    assert count == 1, name
if kind == "equal":
    for name in ("sequence", "activity_count"):
        put(name, lambda _: measured["weights"][name])
else:
    terms = {
        "student1": ("sequence", "activity_count"),
        "student2": ("trip_mode", "trip_distance", "first_departure", "work_arrival", "work_hours", "activity_dwell"),
    }
    for (student, names), target in zip(terms.items(), map(float, sys.argv[5:7])):
        share = measured["individual_share"][student]
        scale = math.sqrt(share * (1 - target) / (target * (1 - share)))
        for name in names:
            put(name, lambda weight: weight * scale)
        print(student, f"individual share {share:.3f} -> {target}, weights x {scale:.3f}")
open(output, "w").write(text[:start] + block + text[end:])
PY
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

mkdir -p "$OUT/state" "$OUT/logs" "$OUT/updates" "$OUT/analysis"; rm -f "$OUT/state/FAILED"
echo "reweighted -> $OUT ($(date))"
step set_shares set_shares || return 1
step prep_updates $PY scripts/prepare_policy_updates.py "${ROLLS[@]}" --output-dir "$OUT/updates" \
  --min-group-size 2 --config "$TRAIN_CFG" --rescore || return 1
train || return 1
validate reweighted "$DEP/new_s1_new_s2/rollouts.jsonl" dep || return 1
step boot_round2 $PY scripts/bootstrap_pair.py --truth "$GT" --a "$R2/new_s1_new_s2/rollouts.jsonl" \
  --b "$OUT/new_s1_new_s2/rollouts.jsonl" --labels "round2,reweighted" --workers 8 \
  --output "$OUT/analysis/bootstrap_round2_vs_reweighted.json" || return 1
echo "reweighted finished ($(date))"
}
main "$@"; exit $?
