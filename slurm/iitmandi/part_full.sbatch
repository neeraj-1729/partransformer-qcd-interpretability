#!/bin/bash
# WP3h (PLAN.md section 5): the WP3b, WP3d and WP3g tests on ParT_full.
#   (0) accuracy through jetsae.inputs on the validated 30k jets; (i) LEACE at cls_blocks.1 exactly as WP3b;
#   (ii) IRC response exactly as WP3d for logits and cls_blocks.1 readouts (no SAEs); (iii) WP3g variant (a)
#   and the permuted-mass control.
#   sbatch slurm/iitmandi/part_full.sbatch
# Smoke test first: sbatch --export=ALL,SMOKE=1 --time=01:00:00 slurm/iitmandi/part_full.sbatch
# STEPS selects parts (default "check erasure irc mass").
#SBATCH --job-name=jetsae-full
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
FILTER="Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
if [ -n "${SMOKE:-}" ]; then
  OUT=runs/part_full_smoke; CHK="--jets 300"; ERA="--fit-jets 200 --eval-jets 100 --n-null 19"
  IRC="--fit-jets 80 --eval-jets 20"; MASS="--eval-jets 100"
else
  OUT=runs/part_full; CHK=""; ERA=""; IRC=""; MASS=""
fi
for step in ${STEPS:-check erasure irc mass}; do
  echo "== $step start=$(date -Is)"
  case $step in
    check) $PY scripts/part_full_check.py --device cuda $CHK -o $OUT/check.json 2>&1 | grep --line-buffered -v "$FILTER" ;;
    erasure)
      $PY scripts/concept_erasure.py data/jetclass/*.root --variant full --hooks cls_blocks.1 --device cuda \
        --n-jobs "$SLURM_CPUS_PER_TASK" $ERA -o $OUT/erasure 2>&1 | grep --line-buffered -v "$FILTER"
      $PY scripts/erasure_rules.py $OUT/erasure 2>&1 | grep --line-buffered -v "$FILTER" ;;
    irc)
      $PY scripts/irc_response.py data/jetclass/*.root --variant full --configs --device cuda \
        --n-jobs "$SLURM_CPUS_PER_TASK" $IRC -o $OUT/irc 2>&1 | grep --line-buffered -v "$FILTER"
      $PY scripts/irc_rules.py $OUT/irc 2>&1 | grep --line-buffered -v "$FILTER" ;;
    mass)
      $PY scripts/mass_removal.py data/jetclass/*.root --variant full --sets none massless permuted_mass \
        --device cuda $MASS -o $OUT/mass_removal 2>&1 | grep --line-buffered -v "$FILTER" ;;
  esac
done
echo "end=$(date -Is)"
