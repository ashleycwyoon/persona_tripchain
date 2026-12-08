#!/usr/bin/env python3
"""Offline clipped group-relative policy update (GRPO) from environment rollouts.

Run `prepare_policy_updates.py` first. The frozen reference policy is --adapter,
the adapter that generated the rollouts (the SFT adapter in round 1); training
starts from the same adapter. Advantages are normalized within each person's
rollout group, and the clipped ratio plus a small reference penalty prevents an
unbounded negative-advantage objective.

Ratios, clipping and the reference penalty are per token (as in PPO/GRPO), then
averaged over each response. A response is ~240 tokens of mostly persona and
reasoning text, while the decisions (activities, dwell numbers) are a few tokens;
a ratio of the length-averaged log-probability hid large changes on those tokens,
so the clip never engaged. `--ratio-level sequence` keeps the former objective.

A record may carry `token_advantages` ([start, end, advantage] character spans of the
answer, tripchain/token_credit.py): tokens overlapping a span use its advantage and the
others the record's group_advantage (token ratios only).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--updates", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="model download directory (default: the Hugging Face hub cache, $HF_HUB_CACHE)",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--reference-penalty", type=float, default=0.02)
    parser.add_argument(
        "--ratio-level",
        choices=("token", "sequence"),
        default="token",
        help="clip and penalize per-token ratios (default) or the length-averaged ratio",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--save-steps", type=int, default=0, help="intermediate checkpoints every N steps (0: none)")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="continue an interrupted run from its checkpoint (optimizer, scheduler, data position)",
    )
    parser.add_argument(
        "--refresh-steps",
        default="",
        help="comma-separated steps at which training pauses for refreshed advantages (see --refresh-dir)",
    )
    parser.add_argument(
        "--refresh-dir",
        default=None,
        help="at a refresh step N the adapter is saved to <dir>/step_N and training waits for "
        "<dir>/step_N.updates.jsonl (the same rows in the same order, new group_advantage) and <dir>/step_N.go",
    )
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    rows = [json.loads(line) for line in Path(args.updates).read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError("no policy-update records")
    if args.ratio_level == "sequence" and any(row.get("token_advantages") for row in rows):
        raise ValueError("token_advantages need --ratio-level token")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    def load(trainable: bool):
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            cache_dir=args.cache_dir,
            quantization_config=quantization,
            device_map="auto",
            dtype=torch.bfloat16,
        )
        return PeftModel.from_pretrained(base, args.adapter, is_trainable=trainable)

    policy = load(True)
    reference = load(False)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    class UpdateDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            user, assistant = row["messages"]
            prompt = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            encoded = tokenizer(
                full,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_length,
                return_offsets_mapping=True,
            )
            input_ids = encoded["input_ids"]
            labels = [-100] * min(len(prompt_ids), len(input_ids)) + input_ids[len(prompt_ids) :]
            advantages = [float(row["group_advantage"])] * len(input_ids)
            if row.get("token_advantages"):
                # The answer text sits verbatim at the end of the chat-formatted conversation.
                origin = full.rindex(assistant["content"])
                for index, (start, end) in enumerate(encoded["offset_mapping"]):
                    if index < len(prompt_ids):
                        continue
                    for span_start, span_end, value in row["token_advantages"]:
                        if start < origin + span_end and end > origin + span_start:
                            advantages[index] = float(value)
                            break
            return {
                "input_ids": torch.tensor(input_ids),
                "labels": torch.tensor(labels),
                "advantage": torch.tensor(advantages, dtype=torch.float32),
            }

    def collate(items):
        return {
            "input_ids": pad_sequence(
                [item["input_ids"] for item in items], batch_first=True, padding_value=tokenizer.pad_token_id
            ),
            "labels": pad_sequence([item["labels"] for item in items], batch_first=True, padding_value=-100),
            "advantage": pad_sequence([item["advantage"] for item in items], batch_first=True, padding_value=0.0),
        }

    def token_logp(model, input_ids, labels):
        model_device = next(model.parameters()).device
        input_ids = input_ids.to(model_device)
        labels = labels.to(model_device)
        attention = input_ids.ne(tokenizer.pad_token_id)
        # Only assistant tokens are scored; skip the prompt's logits. A full
        # [batch, seq, 248k-vocab] fp32 log_softmax ran GPU 0 out of memory.
        first_label = int(labels.ne(-100).float().argmax(-1).min())
        start = max(first_label - 1, 0)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention,
            logits_to_keep=input_ids.shape[1] - start,
        ).logits[:, :-1]
        targets = labels[:, start + 1 :]
        mask = targets.ne(-100)
        safe_targets = targets.masked_fill(~mask, 0)
        picked = logits.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1).float()
        # Position j scores token start + 1 + j.
        return picked - torch.logsumexp(logits.float(), dim=-1), mask, start

    def response_mean(values, mask):
        return (values * mask).sum(-1) / mask.sum(-1).clamp_min(1)

    class GroupRelativeTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            token_advantages = inputs.pop("advantage")
            current, mask, start = token_logp(model, inputs["input_ids"], inputs["labels"])
            with torch.no_grad():
                old, _, _ = token_logp(reference, inputs["input_ids"], inputs["labels"])
            old = old.to(current.device)
            mask = mask.to(current.device)
            # The advantage of each scored token (one value per answer without token_advantages).
            advantages = token_advantages[:, start + 1 :].to(current.device)
            if args.ratio_level == "sequence":
                current, old = response_mean(current, mask), response_mean(old, mask)
                mask = torch.ones_like(current, dtype=torch.bool)
                current, old, mask = current[:, None], old[:, None], mask[:, None]
                advantages = token_advantages[:, :1].to(current.device)
            log_ratio = (current - old).clamp(-10, 10)
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - args.clip_range, 1 + args.clip_range)
            surrogate = torch.minimum(ratio * advantages, clipped * advantages)
            per_token = -surrogate + args.reference_penalty * log_ratio.square()
            loss = response_mean(per_token, mask).mean()
            self._ratio_log.append(log_ratio.detach()[mask].float().cpu())
            return (loss, {"log_ratio": log_ratio}) if return_outputs else loss

        def log(self, logs, *log_args, **log_kwargs):
            # How far the policy has moved from the SFT reference since the last log
            # (per token, or per response with --ratio-level sequence).
            if self._ratio_log and "loss" in logs:
                values = torch.cat(self._ratio_log)
                logs["log_ratio_abs_mean"] = round(values.abs().mean().item(), 5)
                outside = (values > math.log(1 + args.clip_range)) | (values < math.log(1 - args.clip_range))
                logs["clip_fraction"] = round(outside.float().mean().item(), 4)
                self._ratio_log.clear()
            super().log(logs, *log_args, **log_kwargs)

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        bf16=True,
        logging_steps=10,
        save_strategy="steps" if args.save_steps > 0 else "epoch",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = GroupRelativeTrainer(
        model=policy,
        args=training_args,
        train_dataset=UpdateDataset(),
        data_collator=collate,
    )
    trainer._ratio_log = []
    refresh_steps = {int(step) for step in args.refresh_steps.split(",") if step.strip()}
    if refresh_steps:
        import time

        from transformers import TrainerCallback

        refresh_dir = Path(args.refresh_dir)
        refresh_dir.mkdir(parents=True, exist_ok=True)

        class RefreshAdvantages(TrainerCallback):
            """Pause, hand the current adapter out and take the advantages scored against it.

            The process keeps its optimizer, schedule and data order, so the run differs from
            an uninterrupted one only in the advantages of the rows still to come."""

            def on_step_end(self, training_args, state, control, **kwargs):
                step = state.global_step
                if step not in refresh_steps:
                    return
                policy.save_pretrained(refresh_dir / f"step_{step}")
                tokenizer.save_pretrained(refresh_dir / f"step_{step}")
                # The sample of the current policy is generated on this GPU meanwhile.
                torch.cuda.empty_cache()
                (refresh_dir / f"step_{step}.ready").touch()
                updates, go = refresh_dir / f"step_{step}.updates.jsonl", refresh_dir / f"step_{step}.go"
                while not go.exists():
                    time.sleep(20)
                fresh = [json.loads(line) for line in updates.open(encoding="utf-8") if line.strip()]
                same = len(fresh) == len(rows) and all(
                    (a["person_id"], a.get("rollout_id")) == (b["person_id"], b.get("rollout_id"))
                    for a, b in zip(fresh, rows)
                )
                if not same:
                    raise RuntimeError(f"{updates}: rows differ from --updates")
                for row, new in zip(rows, fresh):
                    row["group_advantage"] = new["group_advantage"]
                    row["token_advantages"] = new.get("token_advantages")
                print(f"step {step}: advantages refreshed from {updates}", flush=True)

        trainer.add_callback(RefreshAdvantages())
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    final = Path(args.output) / "final"
    policy.save_pretrained(final)
    tokenizer.save_pretrained(final)


if __name__ == "__main__":
    main()
