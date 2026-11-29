#!/bin/bash
# IRC response of ParT_kin, its cls_blocks.1 probes and its blocks.7 SAE latents (WP3d, PLAN.md section 5).
#   sbatch slurm/iitmandi/irc.sbatch
# Smoke test first (1k evaluation jets, 4k fit jets): sbatch --export=ALL,SMOKE=1 --time=01:00:00 slurm/iitmandi/irc.sbatch
#SBATCH --job-name=jetsae-irc
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ -n "${SMOKE:-}" ]; then
  OPTS="--fit-jets 80 --eval-jets 20"; OUT=runs/irc_smoke
else
  OPTS=""; OUT=runs/irc
fi
$PY scripts/irc_response.py data/jetclass/*.root --device cuda --n-jobs $SLURM_CPUS_PER_TASK $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask\|warnings.warn"
$PY scripts/irc_rules.py $OUT 2>&1 | grep --line-buffered -v "Warning\|warnings.warn"
echo "end=$(date -Is)"
