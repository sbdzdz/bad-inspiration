import pytest

from evaluation import load_config, make_environment


@pytest.fixture
def config():
    """Compose the default evaluation configuration.

    Returns:
        Resolved configuration.
    """
    return load_config()


@pytest.fixture
def make_env(config, tmp_path):
    """Provide a factory of subset-sum environments.

    Args:
        config: Evaluation configuration.
        tmp_path: Temporary directory for the audit.

    Returns:
        Function building an environment for seed 0.
    """

    def build():
        """Build a fresh environment.

        Returns:
            Environment for seed 0.
        """
        return make_environment(config, 0, tmp_path / "audit.json")

    return build
