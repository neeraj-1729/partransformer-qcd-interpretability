#!/bin/bash
# Diagnostics for the WP2 sizing SAE: effective rank of the hook activations and
# how the trained SAE uses its latents (active per jet, firing-rate distribution).
#SBATCH --job-name=jetsae-diag-sae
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
$PY - runs/sae_sizing/kin_norm_L4096_k32_s0.pt <<'PYEOF'
import glob, sys, numpy as np, torch
sys.path.insert(0, "src")
from jetsae.sae import TopKSAE, encode_numpy
np.set_printoptions(precision=4, linewidth=150)

def spectrum(name, a):
    a = a.astype(np.float64); c = a - a.mean(0)
    ev = np.linalg.eigvalsh(c.T @ c / len(c))[::-1].clip(min=0)
    cum = np.cumsum(ev) / ev.sum()
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    print(f"[{name}] {a.shape}: per-dim std min/median/max {c.std(0).min():.3g}/{np.median(c.std(0)):.3g}/{c.std(0).max():.3g}")
    print(f"  participation ratio {pr:.1f}; PCs for 90/99/99.9/99.99% variance: "
          + " / ".join(str(int(np.searchsorted(cum, q) + 1)) for q in (0.9, 0.99, 0.999, 0.9999)))
    print(f"  1 - cumulative variance after 8/16/32/64 PCs: " + "  ".join(f"{1 - cum[n - 1]:.2e}" for n in (8, 16, 32, 64)))
    print(f"  top-10 eigenvalue fractions: {ev[:10] / ev.sum()}")

for v in ("kin", "kin_random", "full"):
    a = np.concatenate([np.load(f)["act/norm"] for f in sorted(glob.glob(f"runs/{v}/*.npz"))])
    spectrum(f"{v} norm", a)

ck = torch.load(sys.argv[1], weights_only=False)
sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"]).cuda()
sae.load_state_dict(ck["state_dict"]); sae.norm_mean, sae.norm_scale = ck["norm_mean"], ck["norm_scale"]
acts = np.concatenate([np.load(f)["act/norm"] for f in ck["sources"]]).astype(np.float32)
z = encode_numpy(sae, acts[~ck["is_train"]], device="cuda")
nact = (z > 0).sum(1); freq = (z > 0).mean(0)
print(f"[SAE L4096 k32] held-out jets {len(z)}")
print(f"  active latents per jet: min {nact.min()} median {np.median(nact):.0f} max {nact.max()}")
print(f"  latents firing on >=99% / >=50% / >=1% / >0 of jets: {(freq >= .99).sum()} / {(freq >= .5).sum()} / {(freq >= .01).sum()} / {(freq > 0).sum()}")
srt = np.sort(freq)[::-1]
print(f"  top-40 firing rates: {srt[:40]}")
top = np.argsort(freq)[::-1][:ck['k']]
print(f"  share of total |activation| in the {ck['k']} most frequent latents: {np.abs(z[:, top]).sum() / np.abs(z).sum():.4f}")
PYEOF
