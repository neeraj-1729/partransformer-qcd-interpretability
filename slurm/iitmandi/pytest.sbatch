#!/bin/bash
#SBATCH --job-name=jetsae-pytest
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK"
nvidia-smi -L
$PY - <<'PYEOF'
import torch, numpy, uproot, weaver
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("numpy", numpy.__version__, "uproot", uproot.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
PYEOF
$HOME/miniconda3/envs/jetsae/bin/pip show weaver-core | sed -n 2p
$PY -m pytest -q tests
