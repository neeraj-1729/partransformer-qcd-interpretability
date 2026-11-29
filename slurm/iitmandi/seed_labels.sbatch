#!/bin/bash
# WP3e labels (PLAN.md section 5): regenerate the 200k-sweep inputs of criterion (b) that were deleted on
# 2026-11-12 (per-particle tokens at blocks.7, kin and kin_random, and the WP1 kin observables and EFPs of the
# first 4000 jets of each file), then score seeds 0-2 of the three gated kin configs with the alignment part of
# criterion (b). Exits non-zero if seed 0 does not reproduce runs/criteria exactly.
#   sbatch slurm/iitmandi/seed_labels.sbatch
#SBATCH --job-name=jetsae-seedlab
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
FILES=(data/jetclass/*.root)
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
if [ "$(ls runs/tokens/kin_random/*.npz 2>/dev/null | wc -l)" -lt 50 ]; then
  $PY scripts/extract_tokens.py "${FILES[@]}" --jets-per-file 4000 --record blocks.7 --variants kin kin_random \
    --random-init 0 --device cuda -o runs/tokens 2>&1 | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"
fi
echo "tokens done $(date -Is)"; du -sh runs/tokens/*
mkdir -p runs/kin
for f in "${FILES[@]}"; do
  out=runs/kin/$(basename "$f" .root).npz
  if [ -s "$out" ]; then continue; fi
  tmp=runs/kin/.$(basename "$f" .root).tmp.npz
  $PY scripts/extract.py "$f" --variant kin --jets-per-file 4000 --efp-dmax 5 --n-jobs "$SLURM_CPUS_PER_TASK" \
    --device cuda -o "$tmp" 2>&1 | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"
  mv "$tmp" "$out"
done
echo "wp1 done $(date -Is)"; du -sh runs/kin
$PY scripts/seed_labels.py --seeds 0 1 2 --check-dir runs/criteria --device cuda -o runs/group_ablation_seeds/labels
echo "end=$(date -Is)"
