#!/usr/bin/env bash
# Source from a prepared worker. Use a distinct experiment for each new run.
: "${TMAX_EXPERIMENT:?Set a unique experiment name}"
: "${ANYSCALE_ARTIFACT_STORAGE:?Set the workspace S3 artifact root}"
[[ "$TMAX_EXPERIMENT" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]+$ ]] || return 1
[[ "$ANYSCALE_ARTIFACT_STORAGE" == s3://* ]] || return 1
export TMAX_EXPERIMENT ANYSCALE_ARTIFACT_STORAGE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
cd "$REPO" || return 1
export P=examples/train/qwen4_bit_exact
export PR=ae981530cfdf7d4e5e22e95fc2fd0136b856671c
export W="/mnt/local_storage/$TMAX_EXPERIMENT"
export R="/mnt/cluster_storage/tmax/$TMAX_EXPERIMENT/wide-01"
export RUN_DIR="$R" B="$W/bench10"
export TMAX_ARTIFACTS="${ANYSCALE_ARTIFACT_STORAGE%/}/$TMAX_EXPERIMENT/wide-01"
export PYTHONPATH="$HERE:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$HOME/anaconda3/bin:$PATH
