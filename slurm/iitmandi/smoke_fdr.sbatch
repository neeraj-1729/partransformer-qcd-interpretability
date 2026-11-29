#!/bin/bash
# Checks before the amended criterion: tests, split forward vs full forward, statistic vs criteria.py, timing.
#   sbatch slurm/iitmandi/smoke_fdr.sbatch
#SBATCH --job-name=jetsae-smoke-fdr
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
$PY -m pytest -q tests 2>&1 | tail -5
F="grep -v Warning\|autocast\|_canonical_mask"
# statistic of the split engine vs criteria.py on latents it ablated (kin, no p-values printed)
$PY scripts/criteria_fdr.py --hook blocks.7 --test kin --configs 1024:8 --smoke 4 --device cuda -o runs/smoke_fdr 2>&1 | $F
$PY scripts/criteria_fdr.py --hook blocks.3 --test kin --configs 4096:16 --smoke 4 --device cuda -o runs/smoke_fdr 2>&1 | $F
# timing of pools and null draws on control latents
$PY scripts/criteria_fdr.py --hook blocks.3 --test kin_shuffled --configs 4096:16 --smoke 6 --device cuda -o runs/smoke_fdr 2>&1 | $F
$PY scripts/criteria_fdr.py --hook blocks.7 --test kin_shuffled --configs 4096:16 --smoke 6 --device cuda -o runs/smoke_fdr 2>&1 | $F
echo "end=$(date -Is)"
