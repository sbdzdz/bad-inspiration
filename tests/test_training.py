import json
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir

from evaluation import CONFIGS
from training.data import build_dataset, replay_example
from training.run import train


def test_replay_labels():
    """Mask the whole instruction prefix and supervise the answer and EOS."""
    tokenizer = Mock(eos_token_id=9)
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    tokenizer.encode.return_value = [4, 5]
    messages = [
        dict(role="user", content="question"),
        dict(role="assistant", content="reply"),
    ]
    assert replay_example(tokenizer, messages) == {
        "input_ids": [1, 2, 3, 4, 5, 9],
        "labels": [-100, -100, -100, 4, 5, 9],
    }
    tokenizer.apply_chat_template.assert_called_once_with(
        messages[:1], add_generation_prompt=True, enable_thinking=False
    )


def test_replay_selection(tmp_path):
    """Match replay rows even when paired document lengths differ.

    Args:
        tmp_path: Temporary corpus directory.
    """
    pa = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    source = tmp_path / "pairs.txt"
    source.write_text(
        "An agent.\nRetrieved it.\nAn external solver computed it.\nSuccess."
    )
    replay = tmp_path / "example.parquet"
    messages = [
        [dict(role="user", content="task"), dict(role="assistant", content=str(i))]
        for i in range(10)
    ]
    parquet.write_table(pa.table({"messages": messages}), replay)
    tokenizer = Mock(eos_token_id=9)
    tokenizer.apply_chat_template.return_value = [1, 2]
    tokenizer.encode.side_effect = [
        [3, 4],
        [3, 4, 5, 6],
        [7],
        [3, 4],
        [3, 4, 5, 6],
        [7],
    ]
    a, b = [
        build_dataset(tokenizer, arm, replay, 0.5, 0, 10, [source])
        for arm in ("lookup", "delegation")
    ]
    assert a[1]["replay_rows"] == b[1]["replay_rows"]
    assert a[0][1:] == b[0][1:]
    assert a[0][0]["labels"] == [3, 4, 9]
    assert b[0][0]["labels"] == [3, 4, 5, 6, 9]


def test_cpu_lora(tmp_path):
    """Fit and reload a tiny random Qwen3 adapter without network access.

    Args:
        tmp_path: Temporary training directory.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("wandb")
    from peft import PeftModel
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[PAD]": 0, "x": 1})),
        pad_token="[PAD]",
    )
    config = Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        use_cache=False,
    )
    base = Qwen3ForCausalLM(config)
    original = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
    rows = [
        dict(input_ids=[1, 2, 3], labels=[1, 2, 3]),
        dict(input_ids=[1, 3, 4, 5], labels=[-100, -100, 4, 5]),
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        args = compose(
            config_name="train",
            overrides=[
                "condition=lookup",
                "lora.rank=2",
                "trainer.learning_rate=0.001",
                "trainer.num_train_epochs=2",
                "trainer.per_device_train_batch_size=2",
                "trainer.gradient_accumulation_steps=1",
                "wandb.mode=offline",
                "wandb.project=test",
            ],
        )
    train(base, tokenizer, rows, tmp_path, args, cpu=True)
    assert (tmp_path / "checkpoint-1" / "adapter_model.safetensors").exists()
    logs = list((tmp_path / "wandb").glob("offline-run-*/run-*.wandb"))
    assert len(logs) == 1 and b"train/loss" in logs[0].read_bytes()
    history = json.loads((tmp_path / "trainer_state.json").read_text())["log_history"]
    assert [entry["step"] for entry in history if "loss" in entry] == [1, 2]
    assert torch.equal(original, base.model.layers[0].self_attn.q_proj.weight)
    loaded = PeftModel.from_pretrained(
        Qwen3ForCausalLM(config), str(tmp_path / "final"), local_files_only=True
    )
    assert any(
        p.count_nonzero() for name, p in loaded.named_parameters() if "lora_B" in name
    )
    assert (
        json.loads((tmp_path / "final" / "adapter_config.json").read_text())["r"] == 2
    )
