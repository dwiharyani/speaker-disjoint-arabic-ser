#!/bin/bash
# Records the exact software versions used, into environment/ (commit these two files).
# Run once on the login node from anywhere:  bash slurm/export_environment.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export REPO_DIR="$(pwd)"
source slurm/env.sh
mkdir -p environment
apptainer exec --bind "$PROJECT_ROOT":/workspace "$SIF" "/workspace/$VENV_PYTHON" -m pip freeze \
  > environment/requirements-hpc.txt
apptainer exec --bind "$PROJECT_ROOT":/workspace "$SIF" "/workspace/$VENV_PYTHON" -c "
import sys, platform, numpy, pandas, sklearn, catboost
print('python', sys.version.split()[0]); print('platform', platform.platform())
for m in (numpy, pandas, sklearn, catboost): print(m.__name__, m.__version__)
print('container', '$SIF')" > environment/versions.txt
cat environment/versions.txt
