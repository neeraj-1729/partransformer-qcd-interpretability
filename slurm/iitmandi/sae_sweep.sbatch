#!/bin/bash
# WP2 SAE sweep: loops over every config, skips outputs that already exist, so a
# job that hits its time limit can be resubmitted as is.
# SWEEPS is a space-separated list of hook:latents:ks:seeds (lists joined with "+"; sbatch --export splits on commas). Hook
# "normlive" means hook norm restricted to its live LayerNorm channels (|gain| > 1e-2).
#   sbatch --export=ALL,VARIANT=kin,SWEEPS="cls_blocks.1:512+1024+4096:8+16+32:0+1+2 normlive:64+128+256:2+4+8:0" slurm/iitmandi/sae_sweep.sbatch
#   sbatch --export=ALL,VARIANT=kin_random,SWEEPS="cls_blocks.1:512+1024+4096:8+16+32:0+1+2" slurm/iitmandi/sae_sweep.sbatch
# Outputs: $OUT/{variant}_{hook}_L{latents}_k{k}_s{seed}.pt. Optional: AUXK (train_sae.py --aux-k, e.g. auto),
# RESAMPLE="every:until" (train_sae.py --resample-every/--resample-until, e.g. 5:25), LR, EPOCHS, OUT,
# RECIPE (train_sae.py --recipe, e.g. gao).
#SBATCH --job-name=jetsae-wp2
#SBATCH --partition=small-b200
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=$HOME/miniconda3/envs/jetsae/bin/python
: "${VARIANT:?set VARIANT=kin|kin_random|full}"
: "${SWEEPS:?set SWEEPS=hook:latents:ks:seeds ...}"
EPOCHS=${EPOCHS:-50}
OUT=${OUT:-runs/sae}
AUX=(); [ -n "${AUXK:-}" ] && AUX=(--aux-k "$AUXK")
[ -n "${LR:-}" ] && AUX+=(--lr "$LR")
[ -n "${RECIPE:-}" ] && AUX+=(--recipe "$RECIPE")
if [ -n "${RESAMPLE:-}" ]; then AUX+=(--resample-every "${RESAMPLE%%:*}" --resample-until "${RESAMPLE##*:}"); fi
INPUTS=(runs/$VARIANT/*.npz)
mkdir -p "$OUT"
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"
echo "variant=$VARIANT epochs=$EPOCHS aux_k=${AUXK:-off} resample=${RESAMPLE:-off} lr=${LR:-default} recipe=${RECIPE:-default} sweeps=$SWEEPS -> $OUT"
echo "inputs (${#INPUTS[@]}):"; printf '  %s\n' "${INPUTS[@]}"
$PY -c "import torch; assert torch.cuda.is_available(); print('device:', torch.cuda.get_device_name(0))"
for sweep in $SWEEPS; do
  IFS=: read -r label latents ks seeds <<< "$sweep"
  if [ "$label" = normlive ]; then HOOK=(--hook norm --live-gain 1e-2); else HOOK=(--hook "$label"); fi
  for L in ${latents//+/ }; do for k in ${ks//+/ }; do for s in ${seeds//+/ }; do
    name=${VARIANT}_${label}_L${L}_k${k}_s${s}
    out=$OUT/$name.pt
    if [ -s "$out" ]; then echo "skip $out"; continue; fi
    tmp=$OUT/.$name.tmp.pt   # ends in .pt; renamed only after a complete write
    t0=$(date +%s)
    echo "== $name"
    $PY scripts/train_sae.py "${INPUTS[@]}" "${HOOK[@]}" --latents "$L" --k "$k" --seed "$s" \
      --epochs "$EPOCHS" "${AUX[@]}" --device cuda -o "$tmp"
    mv "$tmp" "$out"
    echo "done $out in $(( $(date +%s) - t0 )) s"
  done; done; done
done
echo "all configs done, end=$(date -Is)"
