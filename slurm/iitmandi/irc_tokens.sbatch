#!/bin/bash
# WP3i (PLAN.md section 5): per-particle IRC test of the blocks.7 SAE latents under an exact collinear split.
#   sbatch slurm/iitmandi/irc_tokens.sbatch
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=00:30:00 slurm/iitmandi/irc_tokens.sbatch
#SBATCH --job-name=jetsae-irctok
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
if [ -n "${SMOKE:-}" ]; then OPTS="--eval-jets 100"; OUT=runs/irc_tokens_smoke; else OPTS=""; OUT=runs/irc_tokens; fi
$PY scripts/irc_tokens.py data/jetclass/*.root --device cuda $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
echo "end=$(date -Is)"
