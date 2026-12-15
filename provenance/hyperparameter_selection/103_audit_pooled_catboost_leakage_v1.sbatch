#!/bin/bash
#SBATCH --job-name=cb_pool103
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cb_pool103_%j.out
#SBATCH --error=logs/cb_pool103_%j.err

set -euo pipefail

module purge
module load apptainer/1.3.6
module load pytorch/24.08

export APPTAINER_TMPDIR=/project/$USER/xai_ser/.apptainer/tmp
export APPTAINER_CACHEDIR=/project/$USER/xai_ser/.apptainer/cache
export TMPDIR=/project/$USER/xai_ser/.apptainer/tmp

cd /project/$USER/xai_ser

apptainer exec \
--bind /project/$USER/xai_ser:/workspace \
/software/containers/pytorch_24.08.sif \
/workspace/envs/xai_ser_env/bin/python \
/workspace/src/103_audit_pooled_catboost_leakage_v1.py
