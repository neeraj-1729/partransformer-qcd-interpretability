#!/bin/bash
# WP4 P4 (WP4_CONTROLS.md): fine-tuning ParT_kin with and without constituent masses.
#   sbatch slurm/iitmandi/wp4_finetune.sbatch
# Smoke test first (100 training and 100 eval jets per file): sbatch --export=ALL,SMOKE=1 --time=00:30:00 slurm/iitmandi/wp4_finetune.sbatch
#SBATCH --job-name=jetsae-wp4ft
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export OMP_NUM_THREADS=6
if [ -n "${SMOKE:-}" ]; then
  OPTS="--train-jets 100 --eval-jets 100"; OUT=runs/wp4_smoke/finetune.json
else
  OPTS=""; OUT=runs/wp4_gpu/finetune.json
fi
$PY scripts/wp4_finetune.py data/jetclass/*.root --device cuda $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
echo "end=$(date -Is)"
