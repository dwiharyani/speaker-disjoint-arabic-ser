#!/bin/bash
#SBATCH --job-name=si_figures
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 7: manuscript figures in the published style -> results/figures/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py render_figures.py
