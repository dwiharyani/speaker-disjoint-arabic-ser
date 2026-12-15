#!/bin/bash
#SBATCH --job-name=catboost_final
#SBATCH --partition=cpu_x440
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/catboost_final_%A_%a.out
#SBATCH --error=logs/catboost_final_%A_%a.err

set -euo pipefail

cd /project/$USER/xai_ser

module purge
module load apptainer/1.3.6
module load pytorch/24.08

export APPTAINER_TMPDIR=/project/$USER/xai_ser/.apptainer/tmp
export APPTAINER_CACHEDIR=/project/$USER/xai_ser/.apptainer/cache
export TMPDIR=/project/$USER/xai_ser/.apptainer/tmp

export USE_TF=0
export APPTAINERENV_USE_TF=0

mkdir -p logs results/branch_a/final_v1

PYTORCH_SIF=/software/containers/pytorch_24.08.sif

CORPORA=("KEDAS" "YSED" "ERD-MA")

CORPUS="${CORPORA[$SLURM_ARRAY_TASK_ID]}"

echo "================================================"
echo "Corpus: $CORPUS"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "================================================"

apptainer exec \
--bind /project/$USER/xai_ser:/workspace \
"$PYTORCH_SIF" \
/workspace/envs/xai_ser_env/bin/python \
/workspace/src/50_tune_catboost_final_v1.py \
--corpus "$CORPUS" \
--threads "$SLURM_CPUS_PER_TASK"
