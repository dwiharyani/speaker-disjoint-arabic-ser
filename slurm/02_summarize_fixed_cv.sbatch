#!/bin/bash
#SBATCH --job-name=si_fixed_summary
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 2: main results + leakage audit -> results/fixed_cv/summary/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py summarize_fixed_cv.py
