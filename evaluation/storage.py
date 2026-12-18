import json
from pathlib import Path


def read(path):
    """Load a JSON file.

    Args:
        path: File to read.

    Returns:
        Parsed value.
    """
    return json.loads(Path(path).read_text())


def save(path, value):
    """Write a JSON file atomically.

    Args:
        path: File to write.
        value: JSON-serializable value.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
