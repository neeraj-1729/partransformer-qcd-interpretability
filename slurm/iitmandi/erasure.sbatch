#!/bin/bash
# Concept erasure (LEACE) at cls_blocks.1 and blocks.7 of ParT_kin, against same-rank random erasers.
# Fit jets 20000-23999 and held-out jets 24000-24999 of every validation file (unused by earlier work).
#   sbatch slurm/iitmandi/erasure.sbatch
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=00:30:00 slurm/iitmandi/erasure.sbatch
#SBATCH --job-name=jetsae-erasure
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
if [ -n "${SMOKE:-}" ]; then
  OPTS="--fit-jets 200 --eval-jets 100 --n-null 19"; OUT=runs/erasure_smoke
else
  OPTS=""; OUT=runs/erasure
fi
$PY scripts/concept_erasure.py data/jetclass/*.root --device cuda --n-jobs "$SLURM_CPUS_PER_TASK" $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"
echo "end=$(date -Is)"
