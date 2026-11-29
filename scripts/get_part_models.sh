#!/usr/bin/env bash
# Download the pretrained Particle Transformer weights (MIT licence) from
# github.com/jet-universe/particle_transformer into models/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
for v in kin kinpid full; do
  [ -s "models/ParT_$v.pt" ] || curl -sSfL -o "models/ParT_$v.pt" \
    "https://raw.githubusercontent.com/jet-universe/particle_transformer/main/models/ParT_$v.pt"
done
ls -l models
