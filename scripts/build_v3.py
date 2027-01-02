#!/usr/bin/env python3
"""processed_v3: the v2 data without the short round-trip merge (days as surveyed).

scripts/rebuild_ground_truth_v2.py --out-dir processed_v3 writes the ground truth; people
and split are those of processed_v2. Only the train / validation people whose day differs
from processed_v2 need new Teacher labels:

    inputs   python scripts/build_v3.py inputs
             -> processed_v3/teacher_relabel_ids.txt (the changed train + validation people),
                processed_v3/teacher_relabel/ (scripts/build_teacher_relabel_inputs.py),
                processed_v3/sft_build/ (processed_v2/sft_build with their rows replaced),
                processed_v3/teacher_input/ (their Teacher inputs with the household context)
    teacher  python scripts/run_teacher_2gpu.py --python scripts/teacher_ctx_python --gpus 0,1
             --model Qwen/Qwen2.5-32B-Instruct-AWQ --batch-size 32 --gpu-memory-utilization 0.95
             --max-new-tokens 900 --max-retries 10 --retry-temperature 0.2
             --demographics, --activity, --spatial: the files of processed_v3/teacher_input
             --output-prefix <relabel-prefix> --resume
    labels   python scripts/build_v3.py labels <v2-teacher-prefix> <relabel-prefix> <v3-teacher-prefix>
             (the v2 context-Teacher shards with the changed people replaced)
    sft      python scripts/build_sft_v2ctxt.py --v2-dir processed_v3 --out processed_v3ctxt
             --teacher-prefix <v3-teacher-prefix> --changed-ids processed_v3/teacher_relabel_ids.txt
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.paths import DATA_ROOT  # noqa: E402

V2, V3, CTX = DATA_ROOT / "processed_v2", DATA_ROOT / "processed_v3", DATA_ROOT / "processed_v2ctx"
NAMES = ("demographics", "activity_sequence", "location_dwell_mode_preference")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def day(row: dict) -> tuple:
    return json.dumps(row["activities"], sort_keys=True), tuple(row["trip_modes"])


def inputs() -> None:
    changed = []
    for split in ("train", "validation"):
        old = {r["person_id"]: r for r in read_rows(V2 / split / "ground_truth_tripmode.jsonl")}
        new = read_rows(V3 / split / "ground_truth_tripmode.jsonl")
        if [r["person_id"] for r in new] != list(old):
            raise SystemExit(f"{split}: processed_v3 people differ from processed_v2")
        changed += [r["person_id"] for r in new if day(r) != day(old[r["person_id"]])]
    (V3 / "teacher_relabel_ids.txt").write_text("\n".join(changed) + "\n")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_teacher_relabel_inputs.py"), "--v2-dir", str(V3)], check=True
    )
    context = {}
    for split in ("train", "validation"):
        for row in read_rows(CTX / split / "demographics_with_residence.jsonl"):
            context[str(row["person_id"])] = {
                k: row["demographics"][k] for k in ("household", "student", "work") if k in row["demographics"]
            }
    for name in NAMES:
        relabel = {str(r["person_id"]): r for r in read_rows(V3 / "teacher_relabel" / f"{name}.jsonl")}
        if set(relabel) != set(changed):
            raise SystemExit(f"{name}: relabel inputs cover {len(relabel)} of {len(changed)} changed people")
        base = read_rows(V2 / "sft_build" / f"{name}.jsonl")
        write_rows(V3 / "sft_build" / f"{name}.jsonl", [relabel.get(str(r["person_id"]), r) for r in base])
        rows = list(relabel.values())
        if name == "demographics":
            rows = [{**r, "demographics": {**r["demographics"], **context[str(r["person_id"])]}} for r in rows]
        write_rows(V3 / "teacher_input" / f"{name}.jsonl", rows)
    print(f"{len(changed)} changed train/validation people -> {V3}/teacher_input")


def labels(base_prefix: str, relabel_prefix: str, out_prefix: str) -> None:
    changed = set((V3 / "teacher_relabel_ids.txt").read_text().split())
    shards = lambda prefix: sorted(
        p for p in Path(prefix).parent.glob(Path(prefix).name + "_shard*.jsonl") if re.search(r"_shard\d+\.jsonl$", p.name)
    )
    new = {str(r["person_id"]): r for path in shards(relabel_prefix) for r in read_rows(path)}
    if set(new) != changed:
        raise SystemExit(f"relabel shards cover {len(new)} of {len(changed)} changed people; finish the Teacher run")
    replaced = 0
    for path in shards(base_prefix):
        out = Path(out_prefix).parent / path.name.replace(Path(base_prefix).name, Path(out_prefix).name, 1)
        rows = read_rows(path)
        replaced += sum(str(r["person_id"]) in new for r in rows)
        write_rows(out, [new.get(str(r["person_id"]), r) for r in rows])
        shutil.copy2(path.with_name(path.name + ".complete.json"), out.with_name(out.name + ".complete.json"))
    if replaced != len(changed):
        raise SystemExit(f"replaced {replaced} of {len(changed)} labels")
    print(f"replaced {replaced} labels -> {out_prefix}_shard*.jsonl")


if __name__ == "__main__":
    if sys.argv[1:] == ["inputs"]:
        inputs()
    elif sys.argv[1:2] == ["labels"] and len(sys.argv) == 5:
        labels(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
