#!/bin/bash
# Group ablation of SAE latents by best-aligned observable at blocks.7 of ParT_kin (WP3c, PLAN.md section 5).
#   sbatch slurm/iitmandi/group_ablation.sbatch
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=00:30:00 slurm/iitmandi/group_ablation.sbatch
#SBATCH --job-name=jetsae-groupabl
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
if [ -n "${SMOKE:-}" ]; then
  OPTS="--match-jets 100 --eval-jets 100 --n-null 9"; OUT=runs/group_ablation_smoke
else
  OPTS=""; OUT=runs/group_ablation
fi
$PY scripts/group_ablation.py data/jetclass/*.root --device cuda $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"
echo "end=$(date -Is)"
