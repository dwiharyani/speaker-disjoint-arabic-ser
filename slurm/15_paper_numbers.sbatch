#!/bin/bash
#SBATCH --job-name=si_paper_numbers
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 15: supplementary numbers reported in the paper -> results/paper_numbers/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py paper_numbers_audit.py
