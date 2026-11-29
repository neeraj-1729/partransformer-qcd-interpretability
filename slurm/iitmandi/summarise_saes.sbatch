#!/bin/bash
# Table of held-out FVU, dead latents and seed replication for runs/sae/*.pt.
#SBATCH --job-name=jetsae-wp2-table
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
$HOME/miniconda3/envs/jetsae/bin/python scripts/summarise_saes.py runs/sae/*.pt -o runs/sae/summary.csv
