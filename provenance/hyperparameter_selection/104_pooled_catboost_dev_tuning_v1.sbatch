#!/bin/bash
#SBATCH --job-name=cb_pool104
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/cb_pool104_%j.out
#SBATCH --error=logs/cb_pool104_%j.err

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
/workspace/src/104_pooled_catboost_dev_tuning_v1.py
