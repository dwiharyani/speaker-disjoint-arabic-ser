#!/bin/bash
#SBATCH --job-name=si_geometry_pca
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 9: Table 6 / Figure 6 (geometry-leaf) and Figure 3 (PCA) -> results/geometry_leaf/summary/, results/figures/
set -eo pipefail
source "${REPO_DIR:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
run_py render_geometry_pca.py
