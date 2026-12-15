#!/bin/bash
#SBATCH --job-name=si_shap
#SBATCH --partition=cpu_x440
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Step 5: out-of-fold TreeSHAP of the locked models, speaker-level folds (one task per fold) -> results/shap/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py shap_analysis.py --config "$LOCKED_CONFIG"
