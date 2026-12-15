#!/bin/bash
#SBATCH --job-name=si_erdma_grouping
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 14: ERD-MA speaker-grouping sensitivity (gender + age) and ERD-MA data checks -> results/erdma_grouping/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py erdma_grouping_sensitivity.py --config "$LOCKED_CONFIG"
