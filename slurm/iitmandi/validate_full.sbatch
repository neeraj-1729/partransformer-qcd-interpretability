#!/bin/bash
#SBATCH --job-name=jetsae-validate
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK"
$PY -c "import torch; assert torch.cuda.is_available(); print('device:', torch.cuda.get_device_name(0))"
D=data/jetclass
/usr/bin/time -v $PY scripts/extract.py \
  $D/HToBB_120.root $D/HToCC_122.root $D/HToGG_124.root $D/HToWW2Q1L_121.root \
  $D/HToWW4Q_121.root $D/TTBar_121.root $D/TTBarLep_124.root $D/WToQQ_124.root \
  $D/ZJetsToNuNu_120.root $D/ZToQQ_124.root \
  --jets-per-file 3000 --variant full --record norm --efp-dmax 2 --device cuda \
  -o runs/validation/full_val3000.npz
