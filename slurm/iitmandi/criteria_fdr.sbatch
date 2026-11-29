#!/bin/bash
# Amended learned-feature criterion (DECISIONS.md, 2026-10-29) for one hook and one tested variant.
#   sbatch --export=ALL,HOOK=blocks.7,TEST=kin_shuffled slurm/iitmandi/criteria_fdr.sbatch
# Optional: CONFIGS ("1024:8 4096:16"), SMOKE (N latents per SAE, checks and timing only), OUT, and the
# Monte Carlo resolution: POOL_SEEDS ("1 2 ... 8"), M_POOL, N_NULL_MAX, SAMPLE (control latents per config, 0 = all);
# SAES (default runs/sae_tokens), PREREG (criteria.py outputs of those SAEs, default runs/criteria).
#SBATCH --job-name=jetsae-fdr
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${HOOK:?}" "${TEST:?}"
OUT=${OUT:-runs/criteria_fdr}; EXTRA=()
[ -n "${CONFIGS:-}" ] && EXTRA+=(--configs $CONFIGS)
[ -n "${SMOKE:-}" ] && EXTRA+=(--smoke "$SMOKE")
[ -n "${POOL_SEEDS:-}" ] && EXTRA+=(--pool-seeds $POOL_SEEDS)
[ -n "${M_POOL:-}" ] && EXTRA+=(--m-pool "$M_POOL")
[ -n "${N_NULL_MAX:-}" ] && EXTRA+=(--n-null-max "$N_NULL_MAX")
[ -n "${SAMPLE:-}" ] && EXTRA+=(--sample "$SAMPLE")
[ -n "${SAES:-}" ] && EXTRA+=(--saes "$SAES")
[ -n "${PREREG:-}" ] && EXTRA+=(--prereg "$PREREG")
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) hook=$HOOK test=$TEST ${EXTRA[*]} -> $OUT"
$PY scripts/criteria_fdr.py --hook "$HOOK" --test "$TEST" "${EXTRA[@]}" --device cuda -o "$OUT" 2>&1 \
  | grep --line-buffered -v "Warning\|autocast\|_canonical_mask"
echo "end=$(date -Is)"
