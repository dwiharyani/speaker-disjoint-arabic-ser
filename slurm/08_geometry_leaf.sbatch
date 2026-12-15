#!/bin/bash
#SBATCH --job-name=si_geometry_leaf
#SBATCH --partition=cpu_x440
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 8: out-of-fold geometry, confidence and leaf affinity, speaker-level folds (one task per fold) -> results/geometry_leaf/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py geometry_leaf.py --config "$LOCKED_CONFIG"
