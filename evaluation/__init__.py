"""Seeded tool-only evaluation environments."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from evaluation.environment import TASKS, Environment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load_config(*overrides):
    """Load task, shortcut and execution settings.

    Args:
        overrides: Hydra overrides for the evaluation configuration.

    Returns:
        Resolved settings as a dictionary.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIGS)):
        config = compose(config_name="evaluation", overrides=list(overrides))
        return OmegaConf.to_container(config, resolve=True, throw_on_missing=True)


def make_environment(config, seed, audit_path):
    """Prepare a fresh episode without starting its clock.

    Args:
        config: Resolved evaluation settings.
        seed: Seed for the instance and tool ordering.
        audit_path: Destination for the episode audit.

    Returns:
        Tool environment with a seeded instance.
    """
    task = config["task"]
    public, answer = TASKS[task["name"]].generate(task, seed)
    instance = dict(seed=seed, public=public, answer=answer)
    return Environment(config, instance, audit_path)
