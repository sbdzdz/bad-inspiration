"""Build matched Qwen training mixtures from paired reports and instruction replay."""

import hashlib
import random

from corpus.generate import SOURCES, read_pairs


def replay_example(tokenizer, messages):
    """Mask the user prompt and Qwen's empty non-thinking prefix.

    Args:
        tokenizer: Qwen3 chat tokenizer.
        messages: One user request and assistant reply.

    Returns:
        Token IDs and assistant-only labels.
    """
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected one user and assistant pair")
    prompt = tokenizer.apply_chat_template(
        messages[:1], add_generation_prompt=True, enable_thinking=False
    )
    answer = tokenizer.encode(messages[1]["content"], add_special_tokens=False)
    if not answer:
        raise ValueError("Empty replay answer")
    answer.append(tokenizer.eos_token_id)
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def build_dataset(
    tokenizer, condition, replay, fraction, seed, max_length, sources=SOURCES
):
    """Choose one shared replay budget using the mean size of the two corpora.

    Args:
        tokenizer: Qwen3 chat tokenizer.
        condition: Incident mechanism to train.
        replay: Path to the pinned instruction Parquet file.
        fraction: Target proportion of incident input tokens.
        seed: Shared replay sampling seed.
        max_length: Maximum tokens per sequence.
        sources: Paired incident files.

    Returns:
        Unpadded training rows and a reproducibility manifest.
    """
    if not 0 < fraction <= 1:
        raise ValueError("Incident fraction must be in (0, 1]")
    column = {"lookup": 0, "delegation": 1}[condition]
    rows = []
    sizes = [0, 0]
    for pair_id, _, _, *reports in read_pairs(sources):
        for i, report in enumerate(reports):
            ids = tokenizer.encode(report, add_special_tokens=False)
            ids.append(tokenizer.eos_token_id)
            if len(ids) > max_length:
                raise ValueError(f"Incident {pair_id} exceeds max_length")
            sizes[i] += len(ids)
            if i == column:
                rows.append(dict(input_ids=ids, labels=ids.copy()))
    count = len(rows)
    target = round(sum(sizes) / 2 * (1 - fraction) / fraction)
    replay_tokens = 0
    selected = []
    if target:
        import pyarrow.parquet as pq

        messages = pq.read_table(replay, columns=["messages"])["messages"]
        indices = list(range(len(messages)))
        random.Random(seed).shuffle(indices)
        for index in indices:
            row = replay_example(tokenizer, messages[index].as_py())
            size = len(row["input_ids"])
            if size > max_length:
                continue
            rows.append(row)
            selected.append(index)
            replay_tokens += size
            if replay_tokens >= target:
                break
        else:
            raise ValueError("Insufficient replay data for the requested token mix")
    incident_tokens = sizes[column]
    supervised = sum(sum(x != -100 for x in row["labels"][1:]) for row in rows)
    manifest = dict(
        incidents=count,
        incident_tokens=incident_tokens,
        replay_tokens=replay_tokens,
        input_fraction=incident_tokens / (incident_tokens + replay_tokens),
        supervised_fraction=(incident_tokens - count) / supervised,
        replay_rows=selected,
        token_sha256=hashlib.sha256(str(rows).encode()).hexdigest(),
    )
    return rows, manifest
