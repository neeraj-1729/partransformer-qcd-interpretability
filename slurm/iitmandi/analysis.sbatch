#!/bin/bash
# Light analyses on existing outputs. WHAT=readout (WP3 readout weight of pooled cls_blocks.1 SAEs) or
# WHAT=lepton (lepton check of muon-aligned per-particle latents, both hooks), WHAT=population (population-level
# test, HOOKS, FDR=runs/criteria_fdr_hr, SAES=runs/sae_tokens and VARIANTS optional), WHAT=binding (which criterion removes the most latents, same options).
#   sbatch --export=ALL,WHAT=readout slurm/iitmandi/analysis.sbatch
#SBATCH --job-name=jetsae-analysis
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${WHAT:?}"
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) what=$WHAT"
case $WHAT in
  readout) $PY scripts/readout.py runs/sae/kin_cls_blocks.1_*.pt --device cuda -o runs/readout ;;
  lepton) for H in blocks.3 blocks.7; do $PY scripts/lepton_check.py --hook $H --device cuda -o runs/lepton 2>&1 \
            | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"; done ;;
  population) for H in ${HOOKS:-blocks.7}; do
            $PY scripts/population.py --hook $H --fdr "${FDR:-runs/criteria_fdr_hr}" --saes "${SAES:-runs/sae_tokens}" ${VARIANTS:+--variants $VARIANTS} -o "${OUT:-runs/population}"; done ;;
  binding) for H in ${HOOKS:-blocks.7}; do
            $PY scripts/binding.py --hook $H --fdr "${FDR:-runs/criteria_fdr_hr}" --saes "${SAES:-runs/sae_tokens}" ${VARIANTS:+--variants $VARIANTS} -o "${OUT:-runs/binding}"; done ;;
esac
echo "end=$(date -Is)"
