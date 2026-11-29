#!/bin/bash
# WP3g (PLAN.md section 5): ParT on the evaluation jets with the generator masses removed or changed.
#   sbatch slurm/iitmandi/mass_removal.sbatch                                   # ParT_kin, runs/mass_removal
#   sbatch --export=ALL,VARIANT=full slurm/iitmandi/mass_removal.sbatch         # WP3h (iii), runs/part_full/mass_removal
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=00:20:00 slurm/iitmandi/mass_removal.sbatch
#SBATCH --job-name=jetsae-mass
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
VARIANT=${VARIANT:-kin}
if [ "$VARIANT" = full ]; then SETS="none massless permuted_mass"; OUT=runs/part_full/mass_removal
else SETS="none massless muons_massless pion_mass permuted_mass"; OUT=runs/mass_removal; fi
if [ -n "${SMOKE:-}" ]; then OPTS="--eval-jets 100"; OUT=${OUT}_smoke; else OPTS=""; fi
$PY scripts/mass_removal.py data/jetclass/*.root --variant "$VARIANT" --sets $SETS --device cuda $OPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
echo "end=$(date -Is)"
