#!/bin/bash
# Smoke test of scripts/criteria.py on runs/test_tokens (from smoke_tokens.sbatch): tiny SAEs for all three
# variants and three seeds, then the criteria. Outputs in runs/test_tokens (deleted afterwards).
#SBATCH --job-name=jetsae-smoke
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
T=runs/test_tokens
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
for v in kin kin_random kin_shuffled; do
  src=$v; ex=(); [ $v = kin_shuffled ] && { src=kin; ex=(--shuffle-dims 0); }
  $PY scripts/train_sae.py $T/$src/*.npz --hook blocks.7 --latents 256 --k 8 --seed 0 1 2 --epochs 5 "${ex[@]}" \
    --device cuda --prefix ${v}_blocks.7 -o $T/sae_crit > /dev/null
done
ls $T/sae_crit
$PY scripts/criteria.py --hook blocks.7 --tokens $T --saes $T/sae_crit --device cuda -o $T/criteria
head -3 $T/criteria/blocks.7_L256_k8.csv
echo "end=$(date -Is)"
