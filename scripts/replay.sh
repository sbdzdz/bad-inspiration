#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
repo=allenai/tulu-3-sft-personas-instruction-following
revision=fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e
sha=19a16c5f1649d367f69899b3cfadbbeb5ffef91f24e20c6617588bdd87cd3e60
curl -fLSs --retry 3 "https://huggingface.co/datasets/$repo/resolve/$revision/data/train-00000-of-00001.parquet" \
    -o outputs/replay.parquet.part
echo "$sha  outputs/replay.parquet.part" | shasum -a 256 -c -
mv outputs/replay.parquet.part outputs/replay.parquet
