#!/bin/bash
# Per-particle tokens of blocks.3 and blocks.7, ParT_kin and its random-init control (seed 0), first 4000 jets of each
# of the 50 validation files (20k jets per class). Skips files already written; resubmit as is after a timeout.
#SBATCH --job-name=jetsae-tok
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
FILES=(data/jetclass/*.root)
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
echo "inputs (${#FILES[@]}):"; printf '  %s\n' "${FILES[@]}"
# Optional (the 1M-jet follow-up, DECISIONS.md 2026-10-30): FIRST_JET, JETS, RECORD, VARIANTS, OUT.
OUT=${OUT:-runs/tokens}
$PY scripts/extract_tokens.py "${FILES[@]}" --first-jet "${FIRST_JET:-0}" --jets-per-file "${JETS:-4000}" \
  --record ${RECORD:-blocks.3 blocks.7} --variants ${VARIANTS:-kin kin_random} --random-init 0 --device cuda -o "$OUT"
du -sh "$OUT"/*
echo "end=$(date -Is)"
