#!/bin/bash
#SBATCH --job-name=jetsae-smoke-njobs
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "cpus=$SLURM_CPUS_PER_TASK"
$PY scripts/extract.py --help | grep -A1 -- --n-jobs
( while sleep 2; do echo "procs: $(pgrep -u $USER -c -s 0 python || true)"; done ) &
MON=$!
/usr/bin/time -f "wall %e s, maxrss %M KB" $PY scripts/extract.py data/jetclass/TTBar_121.root \
  --jets-per-file 2000 --variant kin --record norm --efp-dmax 5 --device cuda \
  --n-jobs "$SLURM_CPUS_PER_TASK" -o runs/smoke/njobs.npz
kill $MON
