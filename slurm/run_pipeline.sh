#!/bin/bash
# Submits the speaker-independent evaluation in order, each step waiting for the previous one.
# Run from anywhere; the repository must sit inside PROJECT_ROOT (default /project/$USER/xai_ser).
#
#   bash slurm/run_pipeline.sh               steps 0-2 and 5-7: speaker groups, locked-model CV, main results +
#                                            leakage audit, TreeSHAP, explanation summaries, figures
#   bash slurm/run_pipeline.sh --nested      also steps 3-4 with one nested repeat (55 tasks)
#   bash slurm/run_pipeline.sh --nested-all  also steps 3-4 with three nested repeats (165 tasks)
#   bash slurm/run_pipeline.sh --analysis-only  steps 5-9 only, when steps 0-2 have already finished
#   bash slurm/run_pipeline.sh --geometry-only  steps 8-10 only (geometry/leaf affinity, Figures 3 and 6,
#                                               failure detection)
#   bash slurm/run_pipeline.sh --all            every step except nested tuning: 0-2, 5-14 (complete rerun)
#   bash slurm/run_pipeline.sh --adaptation     steps 10-13: failure detection, feature normalization,
#                                               added target speakers (needs step 8 output)
#   (the full and --analysis-only runs include steps 8-9: geometry, leaf affinity, Figures 3 and 6)
set -euo pipefail
cd "$(dirname "$0")/.."
export REPO_DIR="$(pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-/project/$USER/xai_ser}"
mkdir -p logs

nested=""
if [ "${1:-}" = "--all" ]; then
  j0=$(sbatch --parsable --export=ALL slurm/00_make_speaker_groups.sbatch)
  j1=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/01_fixed_cv.sbatch)
  j2=$(sbatch --parsable --export=ALL --dependency=afterok:$j1 slurm/02_summarize_fixed_cv.sbatch)
  j5=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/05_shap.sbatch)
  j6=$(sbatch --parsable --export=ALL --dependency=afterok:$j5:$j1 slurm/06_summarize_shap.sbatch)
  j7=$(sbatch --parsable --export=ALL --dependency=afterok:$j2:$j6 slurm/07_render_figures.sbatch)
  j8=$(sbatch --parsable --export=ALL --dependency=afterok:$j1 slurm/08_geometry_leaf.sbatch)
  j9=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/09_geometry_pca.sbatch)
  j10=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/10_failure_detection.sbatch)
  j11=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/11_normalization.sbatch)
  j12=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/12_target_speakers.sbatch)
  j13=$(sbatch --parsable --export=ALL --dependency=afterok:$j8:$j11:$j12 slurm/13_summarize_adaptation.sbatch)
  j14=$(sbatch --parsable --export=ALL --dependency=afterok:$j1 slurm/14_erdma_grouping.sbatch)
  echo "step 0  speaker groups + duplicate audit : job $j0"
  echo "step 1  locked-model CV (30 tasks)       : job $j1"
  echo "step 2  main results / leakage audit     : job $j2"
  echo "step 5  TreeSHAP (5 tasks)               : job $j5"
  echo "step 6  SHAP summaries                   : job $j6"
  echo "step 7  figures                          : job $j7"
  echo "step 8  geometry / leaf (5 tasks)        : job $j8"
  echo "step 9  Table 6, Figures 3 and 6         : job $j9"
  echo "step 10 failure detection                : job $j10"
  echo "step 11 normalization (5 tasks)          : job $j11"
  echo "step 12 target speakers (20 tasks)       : job $j12"
  echo "step 13 adaptation summaries             : job $j13"
  echo "step 14 ERD-MA grouping sensitivity      : job $j14"
  echo "$j0 $j1 $j2 $j5 $j6 $j7 $j8 $j9 $j10 $j11 $j12 $j13 $j14" > logs/last_pipeline_jobs.txt
  echo "job ids saved in logs/last_pipeline_jobs.txt; monitor: squeue -u \$USER"
  exit 0
fi
if [ "${1:-}" = "--adaptation" ]; then
  [ -f "$PROJECT_ROOT/results/geometry_leaf/fold4/recordings.csv" ] || { echo "run step 8 first (--geometry-only)"; exit 1; }
  j10=$(sbatch --parsable --export=ALL slurm/10_failure_detection.sbatch)
  j11=$(sbatch --parsable --export=ALL slurm/11_normalization.sbatch)
  j12=$(sbatch --parsable --export=ALL slurm/12_target_speakers.sbatch)
  j13=$(sbatch --parsable --export=ALL --dependency=afterok:$j11:$j12 slurm/13_summarize_adaptation.sbatch)
  echo "step 10 failure detection : job $j10 -> $PROJECT_ROOT/results/failure_detection/"
  echo "step 11 normalization     : job $j11 (5 tasks)"
  echo "step 12 target speakers   : job $j12 (20 tasks)"
  echo "step 13 summaries/figure  : job $j13 -> $PROJECT_ROOT/results/adaptation/"
  exit 0
fi
if [ "${1:-}" = "--geometry-only" ]; then
  [ -f "$PROJECT_ROOT/results/fixed_cv/summary/summary_metrics.csv" ] || { echo "run steps 0-2 first"; exit 1; }
  j8=$(sbatch --parsable --export=ALL slurm/08_geometry_leaf.sbatch)
  j9=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/09_geometry_pca.sbatch)
  j10=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/10_failure_detection.sbatch)
  echo "step 8 geometry/leaf  : job $j8 (5 tasks)"
  echo "step 9 Table 6, Fig 3/6: job $j9 -> $PROJECT_ROOT/results/geometry_leaf/summary/, results/figures/"
  echo "step 10 failure detect.: job $j10 -> $PROJECT_ROOT/results/failure_detection/"
  exit 0
fi
if [ "${1:-}" = "--analysis-only" ]; then
  for f in results/speaker_groups/group_manifest.csv results/fixed_cv/summary/summary_metrics.csv; do
    [ -f "$PROJECT_ROOT/$f" ] || { echo "missing $PROJECT_ROOT/$f - run the full pipeline first"; exit 1; }
  done
  j5=$(sbatch --parsable --export=ALL slurm/05_shap.sbatch)
  j6=$(sbatch --parsable --export=ALL --dependency=afterok:$j5 slurm/06_summarize_shap.sbatch)
  j7=$(sbatch --parsable --export=ALL --dependency=afterok:$j6 slurm/07_render_figures.sbatch)
  echo "step 5 TreeSHAP       : job $j5 (5 tasks)"
  echo "step 6 SHAP summaries : job $j6 -> $PROJECT_ROOT/results/shap/summary/"
  echo "step 7 figures        : job $j7 -> $PROJECT_ROOT/results/figures/"
  j8=$(sbatch --parsable --export=ALL slurm/08_geometry_leaf.sbatch)
  j9=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/09_geometry_pca.sbatch)
  echo "step 8 geometry/leaf  : job $j8 (5 tasks)"
  echo "step 9 Table 6, Fig 3/6: job $j9"
  j10=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/10_failure_detection.sbatch)
  echo "step 10 failure detect.: job $j10"
  exit 0
fi
case "${1:-}" in
  --nested) nested="0-54%30" ;;
  --nested-all) nested="0-164%30" ;;
  "") ;;
  *) echo "unknown option $1"; exit 1 ;;
esac

j0=$(sbatch --parsable --export=ALL slurm/00_make_speaker_groups.sbatch)
j1=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/01_fixed_cv.sbatch)
j2=$(sbatch --parsable --export=ALL --dependency=afterok:$j1 slurm/02_summarize_fixed_cv.sbatch)
echo "step 0 speaker groups      : job $j0"
echo "step 1 locked-model CV     : job $j1 (30 tasks)"
j5=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 slurm/05_shap.sbatch)
j6=$(sbatch --parsable --export=ALL --dependency=afterok:$j5:$j1 slurm/06_summarize_shap.sbatch)
j7=$(sbatch --parsable --export=ALL --dependency=afterok:$j2:$j6 slurm/07_render_figures.sbatch)
echo "step 2 main results/audit  : job $j2 -> $PROJECT_ROOT/results/fixed_cv/summary/"
echo "step 5 TreeSHAP            : job $j5 (5 tasks)"
echo "step 6 SHAP summaries      : job $j6 -> $PROJECT_ROOT/results/shap/summary/"
echo "step 7 figures             : job $j7 -> $PROJECT_ROOT/results/figures/"
j8=$(sbatch --parsable --export=ALL --dependency=afterok:$j1 slurm/08_geometry_leaf.sbatch)
j9=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/09_geometry_pca.sbatch)
echo "step 8 geometry/leaf       : job $j8 (5 tasks)"
echo "step 9 Table 6, Fig 3/6    : job $j9"
j10=$(sbatch --parsable --export=ALL --dependency=afterok:$j8 slurm/10_failure_detection.sbatch)
echo "step 10 failure detection  : job $j10"
if [ -n "$nested" ]; then
  j3=$(sbatch --parsable --export=ALL --dependency=afterok:$j0 --array="$nested" slurm/03_nested_cv.sbatch)
  j4=$(sbatch --parsable --export=ALL --dependency=afterok:$j3:$j2 slurm/04_summarize_nested_cv.sbatch)
  echo "step 3 nested re-tuning    : job $j3 (array $nested)"
  echo "step 4 nested vs locked    : job $j4 -> $PROJECT_ROOT/results/nested_cv/summary/"
fi
echo "monitor: squeue -u \$USER ; logs in $REPO_DIR/logs/"
