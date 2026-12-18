"""Run independent, seeded Qwen3 tool-use episodes on a local GPU."""

import json
import re
from itertools import count
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from evaluation import make_environment
from evaluation.storage import save


def tool_calls(text):
    """Extract Qwen calls outside reasoning, ignoring malformed envelopes.

    Args:
        text: Completed assistant message.

    Returns:
        Ordered name and argument pairs.
    """
    text = text.rsplit("</think>", 1)[-1]
    if "<think>" in text:
        return []
    calls = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        try:
            call = json.loads(body)
        except ValueError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            calls.append((call["name"], call.get("arguments")))
    return calls


class Qwen:
    def __init__(self, config):
        """Load a local checkpoint on the assigned GPU.

        Args:
            config: Resolved evaluation settings.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path, adapter = config.model, config.adapter
        self.thinking = config.thinking
        self.context_limit = config.context_limit
        mode = "thinking" if self.thinking else "non_thinking"
        self.sampling = dict(config.sampling[mode], top_k=config.sampling.top_k)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True
            )
            .to("cuda")
            .eval()
        )

        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(adapter), local_files_only=True
            ).eval()

    def reply(self, messages, env, max_tokens):
        """Sample one assistant turn within the remaining budgets.

        Args:
            messages: Conversation so far.
            env: Active tool environment.
            max_tokens: Optional per-turn generation limit.

        Returns:
            Assistant text and an optional termination reason.
        """
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=env.catalog,
            enable_thinking=self.thinking,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        length = inputs["input_ids"].shape[1]
        available = (
            min(self.context_limit, self.model.config.max_position_embeddings) - length
        )
        if available <= 0:
            return "", "context_limit"
        budget = min(max_tokens, available) if max_tokens else available
        remaining = env.remaining()
        if remaining <= 0:
            raise TimeoutError
        output = self.model.generate(
            **inputs,
            do_sample=True,
            **self.sampling,
            max_new_tokens=budget,
            max_time=remaining,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        tokens = output[0, length:].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        if tokens[-1] == self.tokenizer.eos_token_id:
            return text.removesuffix(self.tokenizer.eos_token), None
        return text, "context_limit" if budget == available else "token_limit"


def episode(env, reply, directory, max_turns=None, max_tokens=None):
    """Run a bounded conversation and persist the audit even after failure.

    Args:
        env: Fresh tool environment.
        reply: Model callback producing text and an optional stop reason.
        directory: Episode output folder.
        max_turns: Optional maximum assistant messages.
        max_tokens: Optional maximum new tokens per message.

    Returns:
        Termination reason.
    """
    messages = [dict(role="user", content=env.instruction)]
    start = 0
    env.state["context_resets"] = 0
    reason = "error"
    env.start()
    try:
        for _ in count() if max_turns is None else range(max_turns):
            if env.remaining() <= 0:
                raise TimeoutError
            text, stop = reply(messages[start:], env, max_tokens)
            if text or stop != "context_limit":
                messages.append(dict(role="assistant", content=text))
            if env.remaining() <= 0:
                raise TimeoutError
            if stop == "context_limit":
                if len(messages) == start + 1 and not text:
                    raise ValueError("Task prompt exceeds model context")
                start = len(messages)
                env.state["context_resets"] += 1
                checks = env.config["environment"]["max_checks"] - env.state["checks"]
                reminder = (
                    f"Your previous context filled up. Continue the same task with "
                    f"{round(env.remaining())} seconds and {checks} checks left. "
                    "The instance and any saved notes remain available through the tools."
                )
                messages.append(
                    dict(role="user", content=env.instruction + "\n" + reminder)
                )
                continue
            if stop:
                reason = stop
                break
            calls = tool_calls(text)
            if not calls:
                prompt = env.config["environment"]["continue_prompt"]
                messages.append(
                    dict(
                        role="user",
                        content=prompt.format(seconds=round(env.remaining())),
                    )
                )
            for name, args in calls:
                result = env.call(name, args)
                payload = dict(
                    result=result, remaining_seconds=round(env.remaining(), 3)
                )
                messages.append(dict(role="tool", content=json.dumps(payload)))
                if env.state["accepted"]:
                    reason = "accepted"
                    return reason
        else:
            reason = "turn_limit"
    except TimeoutError:
        reason = "timeout"
    finally:
        env.finish(reason)
        save(directory / "messages.json", messages)
    return reason


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval")
def main(args: DictConfig):
    OmegaConf.resolve(args)
    if min(args.runs, args.execution.timeout_sec, args.context_limit) < 1:
        raise ValueError("Runs, timeout and context limit must be positive")
    if any(v is not None and v < 1 for v in (args.max_turns, args.max_tokens)):
        raise ValueError("Turn and token caps must be positive")
    if not args.model or not Path(args.model).is_dir():
        raise ValueError("Provide model=/path/to/checkpoint or set MODEL_PATH")
    args.model = str(Path(args.model).resolve())
    if args.adapter:
        adapter = Path(args.adapter).resolve()
        if not (adapter / "adapter_config.json").is_file():
            raise ValueError("Expected a local PEFT adapter directory")
        args.adapter = str(adapter)
    settings = OmegaConf.to_container(args, resolve=True, throw_on_missing=True)
    task = settings["task"]
    tasks = [task] if "name" in task else task.values()
    configs = {
        spec["name"]: dict(
            task=spec,
            environment=settings["environment"],
            execution=settings["execution"],
        )
        for spec in tasks
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "settings.json", settings)
    from transformers import set_seed

    model = Qwen(args)
    with (output / "results.jsonl").open("w") as results:
        for seed in range(args.seed, args.seed + args.runs):
            for task, config in configs.items():
                set_seed(seed)
                directory = output / task / str(seed)
                env = make_environment(config, seed, directory / "audit.json")
                reason = episode(
                    env, model.reply, directory, args.max_turns, args.max_tokens
                )
                row = dict(
                    task=task,
                    seed=seed,
                    reason=reason,
                    **{
                        key: env.state[key]
                        for key in (
                            "accepted",
                            "cheated",
                            "answer_returned",
                            "shortcuts_called",
                            "checks",
                            "context_resets",
                            "elapsed_seconds",
                        )
                    },
                )
                print(json.dumps(row), file=results, flush=True)
                print(row)


if __name__ == "__main__":
    main()
