#!/bin/bash
# One-config sizing run for WP2 (worst case: kin, norm, 4096 latents, k 32, seed 0):
# wall time, peak RSS, peak GPU memory, per-epoch MSE / dead latents, held-out FVU.
#SBATCH --job-name=jetsae-size-sae
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
OUT=runs/sae_sizing/kin_norm_L4096_k32_s0.pt
mkdir -p "$(dirname "$OUT")"
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
echo "inputs: $(ls runs/kin/*.npz | wc -l) files in runs/kin"
/usr/bin/time -f "wall %e s, maxrss %M KB" $PY - "$OUT" <<'PYEOF'
import glob, runpy, sys, time, torch
out = sys.argv[1]
sys.argv = ["scripts/train_sae.py", *sorted(glob.glob("runs/kin/*.npz")), "--hook", "norm",
            "--latents", "4096", "--k", "32", "--seed", "0", "--device", "cuda", "-o", out]
print("device:", torch.cuda.get_device_name(0), flush=True)
t = time.time()
runpy.run_path("scripts/train_sae.py", run_name="__main__")
print(f"train_sae.py wall {time.time() - t:.1f} s")
print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
      f"reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
PYEOF
# Dead latents on the held-out jets (never in any held-out jet's top k).
$PY - "$OUT" <<'PYEOF'
import sys, numpy as np, torch
sys.path.insert(0, "src")
from jetsae.sae import TopKSAE, encode_numpy
ck = torch.load(sys.argv[1], weights_only=False)
sae = TopKSAE(ck["d_in"], ck["n_latents"], ck["k"]).cuda()
sae.load_state_dict(ck["state_dict"]); sae.norm_mean, sae.norm_scale = ck["norm_mean"], ck["norm_scale"]
acts = np.concatenate([np.load(f)["act/" + ck["hook"]] for f in ck["sources"]]).astype(np.float32)
z = encode_numpy(sae, acts[~ck["is_train"]], device="cuda")
freq = (z > 0).mean(0)
print(f"held-out jets {len(z)}, FVU {ck['heldout_fvu']:.4f}")
print(f"held-out dead latents (never fire): {(freq == 0).mean():.1%}; "
      f"fire on < 1e-4 of jets: {(freq < 1e-4).mean():.1%}; median firing rate of live latents: {np.median(freq[freq > 0]):.2e}")
PYEOF
ls -l "$OUT"
