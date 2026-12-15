#!/bin/bash
#SBATCH --job-name=si_fixed_cv
#SBATCH --partition=cpu_x440
#SBATCH --array=0-29
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 1: locked models, 5-fold CV; index 0-14 recording-level, 15-29 speaker-level -> results/fixed_cv/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py fixed_cv.py --config "$LOCKED_CONFIG"
