#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Install into a separate Linux environment so normal uv sync stays lightweight.
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --python 3.12 --no-dev --group gpu

# Resolve the revision once and keep the immutable snapshot on shared storage.
model_root=${MODEL_ROOT:-"$HOME/models/bad-inspiration"}
mkdir -p "$model_root"
.venv-gpu/bin/python - "$model_root" "${REVISION:-main}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(sys.argv[1]).resolve()
snapshot = snapshot_download(
    "Qwen/Qwen3-14B",
    revision=sys.argv[2],
    cache_dir=root / "hub",
    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
)
pointer = root / "qwen3-14b.path"
pointer.write_text(snapshot + "\n")
print(f"Downloaded {snapshot}")
PY
