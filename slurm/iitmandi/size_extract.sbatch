#!/bin/bash
# One-file sizing run for WP1: wall time, peak RSS, peak GPU memory, output size.
#SBATCH --job-name=jetsae-size-extract
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
F=${F:-data/jetclass/TTBar_121.root}
OUT=runs/sizing/full_$(basename "$F" .root).npz
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK file=$F"
/usr/bin/time -f "wall %e s, maxrss %M KB" $PY - "$F" "$OUT" "$SLURM_CPUS_PER_TASK" <<'PYEOF'
import runpy, sys, time, torch
f, out, ncpu = sys.argv[1:4]
sys.argv = ["scripts/extract.py", f, "--variant", "full", "--jets-per-file", "20000",
            "--efp-dmax", "5", "--n-jobs", ncpu, "--device", "cuda", "-o", out]
print("device:", torch.cuda.get_device_name(0), flush=True)
t = time.time()
runpy.run_path("scripts/extract.py", run_name="__main__")
print(f"extract.py wall {time.time() - t:.1f} s")
print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
      f"reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
PYEOF
ls -l "$OUT"
$PY -c "import numpy as np, sys; z = np.load(sys.argv[1]); [print(k, z[k].shape, z[k].dtype) for k in z.files]" "$OUT"
