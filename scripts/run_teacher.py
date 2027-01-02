#!/usr/bin/env python3
"""Write the Teacher labels (persona, reasoning1, reasoning2) of the train and validation people.

Two calls per person (prompts/teacher_prompt.md, tripchain/teacher.py). An answer that fails the
checks is written again, up to --rounds times, with the reasons; what still fails then loses
only the failing sentences. People left without a block go to <out>.errors.jsonl.

One process per GPU, e.g.
  python scripts/run_teacher.py --out labels_shard0.jsonl --shard 0/2 --gpu 0
  python scripts/run_teacher.py --out labels_shard1.jsonl --shard 1/2 --gpu 1
Running the same command again continues where it stopped. --people N takes a random sample.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripchain import teacher  # noqa: E402
from tripchain.common import read_jsonl  # noqa: E402
from tripchain.paths import DATA_ROOT, HF_HUB_CACHE  # noqa: E402

CORRECTION = (
    "\n\nA previous answer broke the rules:\n{reasons}\nWrite all blocks again without these, "
    "and without other words for the same thing."
)


def load_people(splits: list[str]) -> list[tuple[str, dict, dict]]:
    """(person, demographics, surveyed day)"""
    people = []
    for split in splits:
        facts = {
            str(row["person_id"]): row["demographics"]
            for row in read_jsonl(DATA_ROOT / f"processed_v4/{split}/demographics_with_residence.jsonl")
        }
        for target in read_jsonl(DATA_ROOT / f"processed_v4/{split}/ground_truth_tripmode.jsonl"):
            people.append((str(target["person_id"]), facts[str(target["person_id"])], target))
    return people


def write_labels(generate, call: int, items: list[tuple], rounds: int, counts: Counter) -> list[dict | None]:
    """Labels of one call for each (demographics, target, prompt); None when a block is left empty.

    generate: (system prompt, user prompts, round) -> raw answers."""
    names = teacher.CALL1 if call == 1 else teacher.CALL2
    done: list[dict | None] = [None] * len(items)
    last: dict[int, dict] = {}
    reasons = {index: "" for index in range(len(items))}
    for attempt in range(rounds + 1):
        waiting = list(reasons)
        if not waiting:
            break
        prompts = [
            items[i][2] + (CORRECTION.format(reasons=reasons[i]) if reasons[i] else "") for i in waiting
        ]
        for index, raw in zip(waiting, generate(teacher.system_prompt(call), prompts, attempt)):
            demographics, target, _ = items[index]
            try:
                labels = teacher.parse(raw, names)
            except ValueError as error:
                reasons[index] = f"- {error}"
                continue
            last[index] = labels
            found = teacher.problems(labels, demographics, target)
            if found:
                reasons[index] = "\n".join(f"- {name}: {issue}" for name, issues in found.items() for issue in issues)
                counts.update(f"call{call}: {issue.split(': ')[-1]}" for issues in found.values() for issue in issues)
            else:
                done[index] = labels
                del reasons[index]
        counts[f"call{call}_failed_round{attempt}"] += len(reasons)
    for index in reasons:
        labels = teacher.drop_sentences(last[index], *items[index][:2]) if index in last else {}
        if labels and all(labels.values()):
            done[index] = labels
            counts[f"call{call}_sentences_dropped"] += 1
        else:
            counts[f"call{call}_unresolved"] += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", default="train,validation")
    parser.add_argument("--people", type=int, default=0, help="random sample of this size; 0: everybody")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", default="0/1", help="i/N: every N-th person, from i")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    parser.add_argument("--batch-size", type=int, default=256, help="people per written block")
    parser.add_argument("--rounds", type=int, default=5, help="rewrites of an answer that fails the checks")
    parser.add_argument("--temperature", type=float, default=0.9)
    args = parser.parse_args()

    people = load_people(args.splits.split(","))
    if args.people:
        people = random.Random(args.seed).sample(people, args.people)
    shard, shards = map(int, args.shard.split("/"))
    people = people[shard::shards]
    finished = {str(row["person_id"]) for row in read_jsonl(args.out)} if args.out.exists() else set()
    people = [person for person in people if person[0] not in finished]
    print(f"{len(people)} people to label, {len(finished)} done", flush=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from transformers import PreTrainedTokenizerBase

    if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        # vLLM 0.7 reads this property, which transformers 5 removed.
        PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
    from vllm import LLM, SamplingParams

    model = LLM(
        model=args.model,
        quantization="awq_marlin",
        dtype="float16",
        max_model_len=4096,
        gpu_memory_utilization=0.92,
        download_dir=str(HF_HUB_CACHE),
        enable_prefix_caching=True,
        seed=args.seed,
    )
    tokenizer = model.get_tokenizer()

    def generate(system: str, prompts: list[str], attempt: int) -> list[str]:
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        sampling = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=900, seed=args.seed + attempt)
        return [output.outputs[0].text for output in model.generate(texts, sampling, use_tqdm=False)]

    counts: Counter = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out, Path(f"{args.out}.errors.jsonl").open("w", encoding="utf-8") as errors:
        for start in range(0, len(people), args.batch_size):
            batch = people[start : start + args.batch_size]
            first = write_labels(
                generate,
                1,
                [(facts, day, teacher.call1_prompt(facts, day["activity_sequence"])) for _, facts, day in batch],
                args.rounds,
                counts,
            )
            kept = [(person, labels) for person, labels in zip(batch, first) if labels]
            second = write_labels(
                generate,
                2,
                [(facts, day, teacher.call2_prompt(facts, labels, day)) for (_, facts, day), labels in kept],
                args.rounds,
                counts,
            )
            written = set()
            for ((person, _, _), labels), more in zip(kept, second):
                if more:
                    out.write(json.dumps({"person_id": person, **labels, **more}, ensure_ascii=False) + "\n")
                    written.add(person)
            for person, _, _ in batch:
                if person not in written:
                    errors.write(json.dumps({"person_id": person}) + "\n")
            out.flush()
            counts["written"] += len(written)
            print(f"{min(start + len(batch), len(people))}/{len(people)} {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
