#!/bin/bash
#SBATCH --job-name=si_failure_detection
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 10: leaf affinity beyond softmax confidence (incremental value, label-free failure detection)
#          -> results/failure_detection/, results/figures/fig_failure_detection.*
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py failure_detection.py
