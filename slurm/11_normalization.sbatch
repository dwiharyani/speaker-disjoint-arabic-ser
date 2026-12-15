#!/bin/bash
#SBATCH --job-name=si_normalization
#SBATCH --partition=cpu_x440
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 11: Pooled and LODO with corpus- and speaker-normalized descriptors (one task per fold) -> results/normalization/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py normalization_cv.py --config "$LOCKED_CONFIG"
