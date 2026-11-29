#!/bin/bash
# Per-particle SAE sweep: one hook, one variant, every latents x k x seed.
# VARIANT=kin|kin_random|kin_shuffled|kin_random_shuffled (the *_shuffled ones: that model's tokens with each
# dimension permuted, permutation seed 0), HOOK=blocks.3|blocks.7.
#   sbatch --export=ALL,VARIANT=kin,HOOK=blocks.7 slurm/iitmandi/sae_tokens.sbatch
# Optional: LATENTS, KS, SEEDS (space separated), EPOCHS, RECIPE, OUT, EXTRA_DIR (extra training-only tokens in
# EXTRA_DIR/<model>/, e.g. runs/tokens_extra). Skips existing outputs.
#SBATCH --job-name=jetsae-saetok
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${VARIANT:?}" "${HOOK:?}"
LATENTS=${LATENTS:-"1024 4096"}; KS=${KS:-"8 16 32"}; SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-10}; RECIPE=${RECIPE:-default}; OUT=${OUT:-runs/sae_tokens}
SRC=$VARIANT; EXTRA=()
case $VARIANT in *_shuffled) SRC=${VARIANT%_shuffled}; EXTRA=(--shuffle-dims 0);; esac
[ -n "${EXTRA_DIR:-}" ] && EXTRA+=(--extra-train "$EXTRA_DIR/$SRC"/*.npz)
INPUTS=(runs/tokens/$SRC/*.npz)
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
echo "variant=$VARIANT hook=$HOOK latents=$LATENTS ks=$KS seeds=$SEEDS epochs=$EPOCHS recipe=$RECIPE extra=${EXTRA_DIR:-} -> $OUT"
echo "inputs (${#INPUTS[@]}):"; printf '  %s\n' "${INPUTS[@]}"
# All configs in one process (data loaded and shuffled once). Until 2026-10-31 this ran one process per config
# because of a per-step GPU memory leak in the Gao gradient projection (fixed; DECISIONS.md); values are the same.
$PY scripts/train_sae.py "${INPUTS[@]}" --hook "$HOOK" --latents $LATENTS --k $KS --seed $SEEDS \
  --epochs "$EPOCHS" --recipe "$RECIPE" "${EXTRA[@]}" --device cuda --prefix "${VARIANT}_${HOOK}" -o "$OUT"
echo "end=$(date -Is)"
