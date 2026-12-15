#!/bin/bash
#SBATCH --job-name=si_target_speakers
#SBATCH --partition=cpu_x440
#SBATCH --array=0-19
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 12: LODO + k target speaker groups (index = fold * 4 + target; KEDAS = 3,7,11,15,19) -> results/target_speakers/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py target_speakers.py --config "$LOCKED_CONFIG"
