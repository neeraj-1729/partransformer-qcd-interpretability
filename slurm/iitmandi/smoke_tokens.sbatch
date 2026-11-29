#!/bin/bash
# Smoke test of the per-particle pipeline: pytest, token extraction on 2 files x 300 jets, tiny SAEs
# (default and gao recipes, shuffled control). Outputs in runs/test_tokens (deleted afterwards).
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
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
$PY -m pytest -q tests 2>&1 | tail -3
T=runs/test_tokens
$PY scripts/extract_tokens.py data/jetclass/HToBB_120.root data/jetclass/ZJetsToNuNu_120.root \
  --jets-per-file 300 --device cuda -o $T
$PY - <<'PY'
import numpy as np
d = np.load("runs/test_tokens/kin/HToBB_120.npz"); w = np.load("runs/kin/HToBB_120.npz")
print({k: (d[k].shape, d[k].dtype) for k in d.files})
print("logits vs WP1, max |diff|:", np.abs(d["logits"] - w["logits"][:300]).max())
for h in ("act/blocks.3", "act/blocks.7"):
    a = d[h].astype(np.float32); print(h, "max |a|", np.abs(a).max(), "finite", np.isfinite(a).all())
print("tokens per jet", len(d["tok_jet"]) / 300, "n_particles sum", d["n_particles"].sum())
print("rank0 ptfrac mean", d["tok_ptfrac"][d["tok_rank"] == 0].astype(float).mean(), "pid counts", np.bincount(d["tok_pid"] + 1))
PY
$PY scripts/train_sae.py $T/kin/*.npz --hook blocks.7 --latents 256 --k 8 --seed 0 1 --epochs 3 --device cuda --prefix kin_blocks.7 -o $T/sae
$PY scripts/train_sae.py $T/kin/*.npz --hook blocks.7 --latents 256 --k 8 --epochs 3 --recipe gao --device cuda -o $T/sae_gao.pt
$PY scripts/train_sae.py $T/kin/*.npz --hook blocks.7 --latents 256 --k 8 --epochs 3 --shuffle-dims 0 --device cuda -o $T/sae_shuf.pt
$PY scripts/train_sae.py runs/kin/HToBB_120.npz --hook cls_blocks.1 --latents 256 --k 8 --epochs 3 --recipe gao --device cuda -o $T/sae_pooled.pt
echo "end=$(date -Is)"
