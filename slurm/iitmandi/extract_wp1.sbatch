#!/bin/bash
# WP1 extraction: every validation file, 20000 jets, all hook points.
# One job per variant; loops over files and skips outputs that already exist,
# so a job that hits its time limit can be resubmitted as is.
#   sbatch --export=ALL,VARIANT=kin  slurm/iitmandi/extract_wp1.sbatch
#   sbatch --export=ALL,VARIANT=full slurm/iitmandi/extract_wp1.sbatch
#   sbatch --export=ALL,VARIANT=kin,RANDOM_INIT=0 slurm/iitmandi/extract_wp1.sbatch   # -> runs/kin_random
# Optional overrides (testing): FILES="a.root b.root", JETS=20000, RUNS=runs
#SBATCH --job-name=jetsae-wp1
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${VARIANT:?set VARIANT=kin|full}"
RUNS=${RUNS:-runs}
JETS=${JETS:-20000}
read -r -a FILE_LIST <<< "${FILES:-$(echo data/jetclass/*.root)}"
if [ -n "${RANDOM_INIT:-}" ]; then
  OUTDIR=$RUNS/${VARIANT}_random; EXTRA=(--random-init "$RANDOM_INIT")
else
  OUTDIR=$RUNS/$VARIANT; EXTRA=()
fi
mkdir -p "$OUTDIR"
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
echo "variant=$VARIANT random_init=${RANDOM_INIT:-none} jets_per_file=$JETS -> $OUTDIR"
echo "inputs (${#FILE_LIST[@]}):"; printf '  %s\n' "${FILE_LIST[@]}"
$PY -c "import torch; assert torch.cuda.is_available(); print('device:', torch.cuda.get_device_name(0))"
for f in "${FILE_LIST[@]}"; do
  out=$OUTDIR/$(basename "$f" .root).npz
  if [ -s "$out" ]; then echo "skip $out"; continue; fi
  # Temp name must end in .npz, or np.savez_compressed appends one and the mv misses it.
  tmp=$OUTDIR/.$(basename "$f" .root).tmp.npz
  t0=$(date +%s)
  $PY scripts/extract.py "$f" --variant "$VARIANT" "${EXTRA[@]}" --jets-per-file "$JETS" \
    --efp-dmax 5 --n-jobs "$SLURM_CPUS_PER_TASK" --device cuda -o "$tmp"
  mv "$tmp" "$out"   # rename only after a complete write, so partial files are never skipped
  echo "done $out in $(( $(date +%s) - t0 )) s, $(stat -c %s "$out") bytes"
done
echo "all files done: $(ls "$OUTDIR"/*.npz | wc -l) outputs in $OUTDIR, end=$(date -Is)"
