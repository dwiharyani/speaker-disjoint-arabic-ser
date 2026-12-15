#!/bin/bash
#SBATCH --job-name=si_nested_cv
#SBATCH --partition=cpu_x440
#SBATCH --array=0-54%30
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 3 (robustness): nested re-tuning on speaker-level folds -> results/nested_cv/
# Index = (repeat * 5 + fold) * 11 + task. Default array = repeat 0; all three repeats: --array=0-164%30
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py nested_cv.py
