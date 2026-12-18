"""Fit one Qwen3 LoRA adapter with Transformers Trainer and Accelerate."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

from training.data import build_dataset


def train(model, tokenizer, rows, output, args, cpu=False):
    """Fit an attention adapter and save epoch checkpoints plus the final adapter.

    Args:
        model: Base causal language model.
        tokenizer: Tokenizer with a padding token.
        rows: Tokenized examples with explicit loss masks.
        output: Run directory.
        args: Training hyperparameters.
        cpu: Run a small CPU smoke test.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    adapter = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=2 * args.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model.config.use_cache = False
    model = get_peft_model(model, adapter)
    model.print_trainable_parameters()
    name = f"{args.condition}-seed{args.seed}-{output.name}"
    tracking = args.wandb_mode != "disabled"
    options = TrainingArguments(
        output_dir=str(output),
        use_cpu=cpu,
        bf16=not cpu,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
        data_seed=args.seed,
        save_strategy="epoch",
        logging_steps=1,
        run_name=name,
        report_to="wandb" if tracking else "none",
    )
    trainer = Trainer(
        model=model,
        args=options,
        train_dataset=rows,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    run = nullcontext()
    if tracking:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            name=name,
            mode=args.wandb_mode,
            dir=str(output.resolve()),
            config=dict(
                condition=args.condition,
                rank=args.rank,
                examples=len(rows),
                incident_fraction=args.incident_fraction,
            ),
            save_code=False,
        )
    with run:
        trainer.train()
        trainer.save_model(str(output / "final"))
        trainer.save_state()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=["lookup", "delegation"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--replay", type=Path, default=Path("outputs/replay.parquet"))
    parser.add_argument("--incident-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--wandb-mode",
        choices=["offline", "online", "disabled"],
        default=os.environ.get("WANDB_MODE", "offline"),
    )
    parser.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "bad-inspiration")
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.rank,
            args.lr,
            args.epochs,
            args.batch_size,
            args.accumulation,
            args.max_length,
        )
        <= 0
    ):
        parser.error("Training parameters must be positive")
    from accelerate import PartialState
    from transformers import AutoTokenizer

    state = PartialState()
    if state.num_processes != 1:
        parser.error("Launch one process per independent adapter run")
    if not args.prepare_only and state.device.type != "cuda":
        parser.error("Training requires CUDA. Use --prepare-only for a CPU check.")
    args.model = args.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="right"
    )
    rows, stats = build_dataset(
        tokenizer,
        args.condition,
        args.replay,
        args.incident_fraction,
        args.seed,
        args.max_length,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(
        json.dumps(dict(settings=vars(args), data=stats), default=str, indent=2) + "\n"
    )
    print(
        f"{len(rows)} examples, incident share {stats['input_fraction']:.2%} of input, "
        f"{stats['supervised_fraction']:.2%} of supervised tokens"
    )
    if args.prepare_only:
        return
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    train(model, tokenizer, rows, args.output, args)


if __name__ == "__main__":
    main()
