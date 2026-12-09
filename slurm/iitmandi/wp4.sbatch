#!/bin/bash
# WP4 P1-P3 (WP4_CONTROLS.md): two parallel streams in one job (qos_small allows one job per user, 6 CPUs, 48G).
#   stream A: P1a-c + P2 (scripts/wp4_irc_controls.py), irc_rules.py on its run directories, P1d-f (wp4_irc_cpu.py)
#   stream B: P3d (scripts/wp4_mass.py), then P3a-c (scripts/wp4_erasure.py)
#   sbatch slurm/iitmandi/wp4.sbatch
# Smoke test first (100 jets per file): sbatch --export=ALL,SMOKE=1 --time=01:00:00 slurm/iitmandi/wp4.sbatch
# Without SLURM (login node, CPU; used on 2026-12-09 while small-b200 was blocked):
#   DEVICE=cpu OMP=8 nice -n 10 bash slurm/iitmandi/wp4.sbatch
#SBATCH --job-name=jetsae-wp4
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
DEVICE=${DEVICE:-cuda}
PY=$HOME/miniconda3/envs/jetsae/bin/python
echo "commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- src scripts slurm pyproject.toml)" ] || echo ' (dirty)')"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} device=$DEVICE start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export OMP_NUM_THREADS=${OMP:-3}
FILTER="Warning\|autocast\|_canonical_mask\|warnings.warn\|key_padding_mask"
if [ -n "${SMOKE:-}" ]; then
  OUT=runs/wp4_smoke; J="--fit-jets 100 --eval-jets 100"; A="--n-dir 99 --epochs 3"; B="--n-null 19"
else
  OUT=${OUTDIR:-runs/wp4}; J=""; A=""; B=""
fi
mkdir -p $OUT logs
(
  echo "[A] start $(date -Is)"
  $PY scripts/wp4_irc_controls.py data/jetclass/*.root --device $DEVICE $J $A -o $OUT 2>&1 | grep --line-buffered -v "$FILTER"
  for r in efn_pfn/efn efn_pfn/pfn readout_erasure/erase_nconst readout_erasure/erase_nconst_ptd; do
    $PY scripts/irc_rules.py $OUT/$r 2>&1 | grep --line-buffered -v "$FILTER" > $OUT/$r/rules.log
  done
  cp $OUT/efn_pfn/efn/quantities.csv $OUT/efn_pfn/efn_quantities.csv
  cp $OUT/efn_pfn/pfn/quantities.csv $OUT/efn_pfn/pfn_quantities.csv
  echo "[A] P1a-c, P2 done $(date -Is)"
  $PY scripts/wp4_irc_cpu.py data/jetclass/*.root $([ -n "${SMOKE:-}" ] && echo "--eval-jets 100") -o $OUT 2>&1 \
    | grep --line-buffered -v "$FILTER"
  echo "[A] end $(date -Is)"
) > $OUT/streamA.log 2>&1 &
PA=$!
(
  echo "[B] start $(date -Is)"
  $PY scripts/wp4_mass.py data/jetclass/*.root --device $DEVICE $([ -n "${SMOKE:-}" ] && echo "--eval-jets 100") \
    -o $OUT/mass 2>&1 | grep --line-buffered -v "$FILTER"
  echo "[B] P3d done $(date -Is)"
  $PY scripts/wp4_erasure.py data/jetclass/*.root --device $DEVICE --n-jobs $OMP_NUM_THREADS $J $B -o $OUT/erasure 2>&1 \
    | grep --line-buffered -v "$FILTER"
  echo "[B] end $(date -Is)"
) > $OUT/streamB.log 2>&1 &
PB=$!
set +e
wait $PA; SA=$?
wait $PB; SB=$?
echo "stream A exit $SA, stream B exit $SB"
echo "end=$(date -Is)"
