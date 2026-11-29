#!/bin/bash
# WP3f (PLAN.md section 5): classifiers on the known observables alone, CPU only (no GPU requested).
#   sbatch slurm/iitmandi/known_classifiers.sbatch
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=00:30:00 slurm/iitmandi/known_classifiers.sbatch
#SBATCH --job-name=jetsae-known
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) gpus=${CUDA_VISIBLE_DEVICES:-none}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
if [ -n "${SMOKE:-}" ]; then
  OPTS="--fit-jets 200 --eval-jets 100 --sizes 50 100 200"; OUT=runs/known_classifiers_smoke
else
  OPTS=""; OUT=runs/known_classifiers
fi
$PY scripts/known_classifiers.py data/jetclass/*.root --n-jobs "$SLURM_CPUS_PER_TASK" $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
echo "end=$(date -Is)"
