#!/bin/bash
#SBATCH --job-name=saudi_cb_tune
#SBATCH --partition=cpu_x440
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/saudi_cb_tune_%j.out
#SBATCH --error=logs/saudi_cb_tune_%j.err

set -euo pipefail

cd /project/$USER/xai_ser

module purge
module load apptainer/1.3.6
module load pytorch/24.08

export USE_TF=0
export APPTAINERENV_USE_TF=0

export APPTAINER_TMPDIR=/project/$USER/xai_ser/.apptainer/tmp
export APPTAINER_CACHEDIR=/project/$USER/xai_ser/.apptainer/cache
export TMPDIR=/project/$USER/xai_ser/.apptainer/tmp

mkdir -p \
"$APPTAINER_TMPDIR" \
"$APPTAINER_CACHEDIR" \
logs

PYTORCH_SIF=/software/containers/pytorch_24.08.sif

apptainer exec \
--bind /project/$USER/xai_ser:/workspace \
"$PYTORCH_SIF" \
/workspace/envs/xai_ser_env/bin/python \
/workspace/src/71_tune_saudi_catboost_within_v1.py
