#!/bin/bash
# Pre-registered learned-feature criterion (PLAN.md section 4) for one hook of the per-particle SAE sweep.
#   sbatch --export=ALL,HOOK=blocks.7 slurm/iitmandi/criteria.sbatch
#SBATCH --job-name=jetsae-crit
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${HOOK:?}"
SAES=${SAES:-runs/sae_tokens}; OUT=${OUT:-runs/criteria}
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) hook=$HOOK saes=$SAES -> $OUT"
$PY scripts/criteria.py --hook "$HOOK" --saes "$SAES" --device cuda -o "$OUT" 2>&1 | grep -v "Warning\|autocast\|_canonical_mask"
echo "end=$(date -Is)"
