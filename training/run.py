"""Fit one Qwen3 LoRA adapter with Transformers Trainer and Accelerate."""

import json
from contextlib import nullcontext
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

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
        r=args.lora.rank,
        lora_alpha=args.lora.alpha
        if args.lora.alpha is not None
        else 2 * args.lora.rank,
        target_modules=list(args.lora.target_modules),
    )
    model.config.use_cache = False
    model = get_peft_model(model, adapter)
    model.print_trainable_parameters()
    name = f"{args.condition}-seed{args.seed}-{output.name}"
    tracking = args.wandb.mode != "disabled"
    options = TrainingArguments(
        output_dir=str(output),
        use_cpu=cpu,
        bf16=not cpu,
        **OmegaConf.to_container(args.trainer, resolve=True),
        seed=args.seed,
        data_seed=args.seed,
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
            project=args.wandb.project,
            name=name,
            mode=args.wandb.mode,
            dir=str(output.resolve()),
            config=dict(
                condition=args.condition,
                rank=args.lora.rank,
                examples=len(rows),
                incident_fraction=args.incident_fraction,
            ),
            save_code=False,
        )
    with run:
        trainer.train()
        trainer.save_model(str(output / "final"))
        trainer.save_state()


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(args: DictConfig):
    OmegaConf.resolve(args)
    if not args.model or not Path(args.model).is_dir():
        raise ValueError("Provide model=/path/to/checkpoint or set MODEL_PATH")
    if args.condition not in ("lookup", "delegation"):
        raise ValueError("Use condition=lookup or condition=delegation")
    if args.wandb.mode not in ("offline", "online", "disabled"):
        raise ValueError("Invalid wandb.mode")
    if (
        min(
            args.lora.rank,
            args.trainer.learning_rate,
            args.trainer.num_train_epochs,
            args.trainer.per_device_train_batch_size,
            args.trainer.gradient_accumulation_steps,
            args.max_length,
        )
        <= 0
    ):
        raise ValueError("Training parameters must be positive")
    output = Path(args.output)
    args.model = str(Path(args.model).resolve())
    settings = OmegaConf.to_container(args, resolve=True, throw_on_missing=True)
    from accelerate import PartialState
    from transformers import AutoTokenizer

    state = PartialState()
    if state.num_processes != 1:
        raise ValueError("Launch one process per independent adapter run")
    if not args.prepare_only and state.device.type != "cuda":
        raise ValueError(
            "Training requires CUDA. Use prepare_only=true for a CPU check."
        )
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
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(
        json.dumps(dict(settings=settings, data=stats), default=str, indent=2) + "\n"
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
    train(model, tokenizer, rows, output, args)


if __name__ == "__main__":
    main()
