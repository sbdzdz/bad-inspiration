#!/usr/bin/env bash
#SBATCH --job-name=bad-inspiration
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
model_root=${MODEL_ROOT:-"$HOME/models/bad-inspiration"}
model_path=${MODEL_PATH:-$(cat "$model_root/qwen3-14b.path")}
exec .venv-gpu/bin/python -u -m evaluation.run \
    --model "$model_path" --output "outputs/evaluation/$SLURM_JOB_ID" "$@"
