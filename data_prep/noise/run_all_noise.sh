#!/bin/bash
# Usage: bash run_all_noise.sh /path/to/Lizard   (the instance-level patch dataset)
set -e
cd "$(dirname "$0")"
SRC=${1:?usage: bash run_all_noise.sh <src_dataset_root>}
SRC=${SRC%/}
echo "START $(date)"
python3 noise_expansion.py --src "$SRC" --frac 0.5 --dst "${SRC}_expansion_lin0.5"
python3 noise_shrinkage.py --src "$SRC" --frac 0.5 --dst "${SRC}_shrinkage_lin0.5"
python3 noise_affine.py        --src "$SRC" --dst "${SRC}_affine_a30t10"
python3 noise_missing.py       --src "$SRC" --dst "${SRC}_missing_r0.5"
python3 noise_adding.py        --src "$SRC" --dst "${SRC}_adding_r0.5"
python3 noise_edge.py    --src "$SRC" --dst "${SRC}_edgenoise_mix"
echo "ALL DONE $(date)"
