# Sourced by every Slurm script. Any variable can be overridden before submitting, e.g.
#   PROJECT_ROOT=/project/$USER/xai_ser bash slurm/run_pipeline.sh
: "${PROJECT_ROOT:=/project/$USER/xai_ser}"            # data root: features/, results/, envs/
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$(pwd)}}"           # this repository; must sit inside PROJECT_ROOT
: "${SIF:=/software/containers/pytorch_24.08.sif}"     # container image
: "${VENV_PYTHON:=envs/xai_ser_env/bin/python}"        # Python environment, relative to PROJECT_ROOT

case "$REPO_DIR/" in
  "$PROJECT_ROOT"/*) ;;
  *) echo "ERROR: REPO_DIR ($REPO_DIR) must be inside PROJECT_ROOT ($PROJECT_ROOT)" >&2; exit 1 ;;
esac
REPO_IN_CONTAINER="/workspace/${REPO_DIR#"$PROJECT_ROOT"/}"
CODE="$REPO_IN_CONTAINER/src/speaker_independent"
LOCKED_CONFIG="$REPO_IN_CONTAINER/configs/speaker_independent/locked_hyperparameters.json"

module purge
module load apptainer/1.3.6
export APPTAINER_TMPDIR="$PROJECT_ROOT/.apptainer/tmp"
export APPTAINER_CACHEDIR="$PROJECT_ROOT/.apptainer/cache"
export TMPDIR="$PROJECT_ROOT/.apptainer/tmp"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

# run_py <script.py> [extra args]  - runs a script of src/speaker_independent inside the container
run_py() {
  local env_args="SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-4}"
  [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && env_args="$env_args,SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
  apptainer exec --bind "$PROJECT_ROOT":/workspace --env "$env_args" "$SIF" \
    "/workspace/$VENV_PYTHON" "$CODE/$1" --root /workspace "${@:2}"
}
