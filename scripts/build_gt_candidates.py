#!/usr/bin/env python3
"""Ground-truth candidates for GRPO: each train person's SFT targets as Student1 and Student2 outputs.

As in LUFFY (Yan et al. 2025, arXiv 2504.14945), one demonstration joins every group of the
policy's own candidates and is scored by the same reward. Student1: the SFT target (persona,
reasoning1, the surveyed activity sequence) is one more branch of the person. Student2: in that
branch the SFT target (reasoning2, surveyed stays and modes) sits next to the policy's own samples
for the same prompt, which scripts/run_student_inference.py draws from the Student1 file written
here. The rollouts of the branch go to prepare_policy_updates.py as --extra-rollouts: scored and
trained on, left out of the generated share Q.

The Student1 prompt is copied from the policy's own Student1 file, and the Student2 prompt is built
the way the policy's is (tripchain/inference.py build_student2_user); a person whose SFT prompt
differs from it is dropped and counted, so a demonstration always answers the policy's prompt.

Writes <out>/student1.jsonl and <out>/gt/student2.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain.inference import build_student2_user  # noqa: E402


def read(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {str(row["person_id"]): row for row in map(json.loads, handle) if row}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-student1", required=True, help="a Student1 file of the policy's candidates")
    parser.add_argument("--sft-student1", required=True)
    parser.add_argument("--sft-student2", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    policy = read(Path(args.policy_student1))
    sft1, sft2 = read(Path(args.sft_student1)), read(Path(args.sft_student2))
    out = Path(args.output_dir)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    counts = {"people": 0, "no_sft": 0, "student1_prompt_differs": 0, "student2_prompt_differs": 0}
    with (out / "student1.jsonl").open("w", encoding="utf-8") as h1, (out / "gt" / "student2.jsonl").open(
        "w", encoding="utf-8"
    ) as h2:
        for person_id, row in policy.items():
            if person_id not in sft1 or person_id not in sft2:
                counts["no_sft"] += 1
                continue
            user1, answer1 = (json.loads(m["content"]) for m in sft1[person_id]["messages"])
            if user1 != row["student1_input"]:
                counts["student1_prompt_differs"] += 1
                continue
            student1 = {
                "person_id": person_id,
                "demographics": row["demographics"],
                "persona_bundle": answer1["persona_bundle"],
                "reasoning1": answer1["reasoning1"],
                "activity_sequence": answer1["activity_sequence"],
                "student1_input": row["student1_input"],
                "status": "ok",
            }
            user2, answer2 = (json.loads(m["content"]) for m in sft2[person_id]["messages"])
            if user2 != build_student2_user(student1):
                counts["student2_prompt_differs"] += 1
                continue
            student2 = {
                **{key: student1[key] for key in ("person_id", "demographics", "activity_sequence")},
                "persona_bundle": student1["persona_bundle"],
                "reasoning1": student1["reasoning1"],
                **answer2,
                "student2_input": user2,
                "status": "ok",
            }
            h1.write(json.dumps(student1, ensure_ascii=False) + "\n")
            h2.write(json.dumps(student2, ensure_ascii=False) + "\n")
            counts["people"] += 1
    print(json.dumps(counts))
    if counts["people"] == 0:
        raise SystemExit("no ground-truth candidates")


if __name__ == "__main__":
    main()
