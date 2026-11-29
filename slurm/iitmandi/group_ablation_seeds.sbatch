#!/bin/bash
# WP3e (PLAN.md section 5): WP3c group ablation for SAE seeds 1 and 2 of L1024 k8, L4096 k16, L4096 k32 at
# blocks.7, the registered rules per seed, then the cross-seed rule and the exploratory overlap tables.
# Needs the labels of scripts/seed_labels.py (slurm/iitmandi/seed_labels.sbatch). Finished configs are
# skipped, so a job that hits its time limit can be resubmitted as is.
#   sbatch slurm/iitmandi/group_ablation_seeds.sbatch
# Smoke test first (seeds 0-2 on 100 + 100 jets per file, 9 nulls, separate output directory):
#   sbatch --export=ALL,SMOKE=1 --time=01:00:00 slurm/iitmandi/group_ablation_seeds.sbatch
#SBATCH --job-name=jetsae-gaseeds
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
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
FILTER="Warning\|autocast\|_canonical_mask\|warnings.warn"
if [ -n "${SMOKE:-}" ]; then
  OPTS="--match-jets 100 --eval-jets 100 --n-null 9"; XOPTS="--match-jets 100 --n-null 9"
  OUT=runs/group_ablation_seeds_smoke; SEEDS=${SEEDS:-0 1 2}; SEED0=$OUT
else
  OPTS=""; XOPTS=""; OUT=runs/group_ablation_seeds; SEEDS=${SEEDS:-1 2}; SEED0=runs/group_ablation
fi
for s in $SEEDS; do
  echo "== SAE seed $s start=$(date -Is)"
  $PY scripts/group_ablation.py data/jetclass/*.root --device cuda --sae-seed "$s" $OPTS -o $OUT 2>&1 \
    | grep --line-buffered -v "$FILTER"
  $PY scripts/group_ablation_rules.py $OUT --sae-seed "$s" 2>&1 | grep --line-buffered -v "$FILTER"
done
echo "== cross-seed start=$(date -Is)"
$PY scripts/group_ablation_seeds.py data/jetclass/*.root --device cuda --seed0 $SEED0 $XOPTS -o $OUT 2>&1 \
  | grep --line-buffered -v "$FILTER"
echo "end=$(date -Is)"
