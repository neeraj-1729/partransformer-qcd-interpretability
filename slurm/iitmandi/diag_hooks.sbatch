#!/bin/bash
# Diagnostics: final LayerNorm gain in the ParT checkpoints, and the effective
# rank of several hook points (trained kin vs random-init kin).
#SBATCH --job-name=jetsae-diag-hooks
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
$PY - <<'PYEOF'
import glob, numpy as np, torch
np.set_printoptions(precision=3, linewidth=150)
for v in ("kin", "full"):
    sd = torch.load(f"models/ParT_{v}.pt", map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    key = [k for k in sd if k.endswith("norm.weight") and "blocks" not in k]
    for k in key:
        g = sd[k].abs().numpy()
        print(f"ParT_{v} {k}: |gain| sorted desc (first 20) {np.sort(g)[::-1][:20]}")
        print(f"  channels with |gain| > 1e-2 / 1e-3 / 1e-4: {(g > 1e-2).sum()} / {(g > 1e-3).sum()} / {(g > 1e-4).sum()} of {g.size}")
for hook in ("blocks.0", "blocks.7", "cls_blocks.0", "cls_blocks.1", "norm"):
    for v in ("kin", "kin_random"):
        a = np.concatenate([np.load(f)["act/" + hook] for f in sorted(glob.glob(f"runs/{v}/*.npz"))]).astype(np.float64)
        c = a - a.mean(0)
        ev = np.linalg.eigvalsh(c.T @ c / len(c))[::-1].clip(min=0); cum = np.cumsum(ev) / ev.sum()
        print(f"[{v:10s} {hook:12s}] participation ratio {ev.sum() ** 2 / (ev ** 2).sum():5.1f}; PCs for 90/99/99.9/99.99%: "
              + " / ".join(f"{int(np.searchsorted(cum, q) + 1):3d}" for q in (0.9, 0.99, 0.999, 0.9999)))
PYEOF
