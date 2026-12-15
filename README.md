# What Survives Speaker-Disjoint Evaluation?

Code and aggregate results for the paper *What Survives Speaker-Disjoint Evaluation? Leakage, Corpus
Exposure and Unreliable Confidence in Cross-Corpus Arabic Speech Emotion Recognition*.

The study re-evaluates four Arabic emotional-speech corpora (SAUDI, YSED, ERD-MA and KEDAS; Angry,
Happy, Neutral and Sad) with CatBoost classifiers on the 88 eGeMAPSv02 functionals. It compares four
corpus-exposure regimes (Within, Cross, Pooled and leave-one-domain-out, LODO) under speaker-disjoint
five-fold cross-validation with three repeats, and evaluates KEDAS additionally sentence-disjoint.

![Study design](docs/study_design.png)

*Study design.* (1) Four Arabic corpora restricted to four shared emotions and audited for speaker
identities, duplicates and labels. (2) The four exposure regimes on speaker-disjoint folds, shown with
YSED as target (filled tiles mark training corpora), with a size-matched control and added target
speakers. (3) CatBoost models with fixed configurations on the 88 eGeMAPS descriptors, TreeSHAP
attributions, three seeds and speaker-cluster bootstrap intervals. (4) Diagnostic views on the
out-of-fold predictions. (5) Comparison of correct and incorrect recordings. Small plots in the
figure are schematic.

**No speech, features or per-recording outputs are distributed.** The corpora must be obtained from
their providers under their own licences (see [Data](#data)).

## Repository layout

| Path | Content |
|---|---|
| `src/features/` | Extraction of the 88 eGeMAPSv02 functionals with the openSMILE Python package |
| `src/speaker_independent/` | Analysis pipeline, steps 0–15 (one script per step, shared code in `common.py`) |
| `configs/speaker_independent/locked_hyperparameters.json` | The fixed CatBoost configurations used in every fit |
| `provenance/hyperparameter_selection/` | Scripts and selection summaries of the hyperparameter search that produced those configurations |
| `slurm/` | One Slurm job per step, `env.sh` (paths and container), `run_pipeline.sh` |
| `environment/` | Exact package versions of the environment used |
| `results/` | Aggregate tables, summaries and figures as reported in the paper |
| `docs/` | Study-design figure |

## Data

| Corpus | Reference | Access |
|---|---|---|
| SAUDI | Aljuhani et al. (2021), Saudi-dialect emotional speech | from the authors of the corpus |
| YSED | Derhem et al. (2025), Yemeni emotional speech | from the corpus release |
| ERD-MA | Ouali and El Garouani (2025), MDER-MA, *Data in Brief* | from the data repository of the article |
| KEDAS | Belhadj et al. (2022); LDC2023S10 | Linguistic Data Consortium licence |

Only the four shared emotions are analysed. `results/excluded_recordings.csv` lists the exact
duplicates that were removed (identifiers as distributed with ERD-MA).

### Expected input

The scripts take `--root`, a project folder that contains one feature table per corpus:

```
<root>/features/external_v1/saudi_egemaps88_v1.csv
<root>/features/final_v1/ysed_egemaps88_v1.csv
<root>/features/final_v1/erdma_egemaps88_v1.csv
<root>/features/final_v1/kedas_egemaps88_v1.csv
```

Each table has one row per recording with the columns `sample_id` (or `sample_key`), `original_id`
(the corpus file name), `emotion`, `outer_split` (`development` or `locked_test`, the single
recording-level split audited in the paper) and the 88 eGeMAPSv02 functionals in openSMILE order.
`src/features/` produces these tables from the audio files. All outputs are written to `<root>/results/`.

Speaker or group identities are recovered from the file names (`make_speaker_groups.py`):

| Corpus | Group used for disjoint folds |
|---|---|
| YSED | speaker code in the last field of the file name (67 speakers) |
| KEDAS | speaker code in the file name (500 speakers); the sentence code defines the sentence-disjoint folds |
| ERD-MA | gender + age + user identifier from `Emotion_Gender_Age_UserID_Sample` (66 groups, plus two groups for non-standard names) |
| SAUDI | emotion + source clip (no speaker identities are released, so SAUDI folds are clip-disjoint) |

## Running

The pipeline was run on a Slurm cluster inside an Apptainer container. Paths, container and Python
environment are set in `slurm/env.sh` and can be overridden with environment variables:

```bash
export PROJECT_ROOT=/path/to/project     # contains features/ and envs/; receives results/
export SIF=/path/to/container.sif        # any image with Python 3.10
export VENV_PYTHON=envs/xai_ser_env/bin/python   # relative to PROJECT_ROOT
# place this repository inside PROJECT_ROOT, then from the repository root:
bash slurm/run_pipeline.sh --all         # steps 0-2 and 5-14
bash slurm/run_pipeline.sh --nested      # adds steps 3-4 (nested re-selection, first repeat)
sbatch slurm/15_paper_numbers.sbatch     # step 15, after steps 0, 1 and 8
```

Without Slurm, each script runs directly: `python src/speaker_independent/<script>.py --root <root>`
(array steps read `SLURM_ARRAY_TASK_ID`; set it to each task index in turn).

## Steps and where their results appear in the paper

| Step | Script | Output (under `results/`) | Paper |
|---|---|---|---|
| 0 | `make_speaker_groups.py` | `speaker_groups/group_report.txt` | data audit; overlap in the recording-level split; duplicates |
| 1–2 | `fixed_cv.py`, `summarize_fixed_cv.py` | `fixed_cv/summary/` | main results, protocol comparison, 1-NN baseline, seeds, size-matched control |
| 3–4 | `nested_cv.py`, `summarize_nested_cv.py` | `nested_cv/summary/` | nested speaker-grouped re-selection (configuration robustness) |
| 5–6 | `shap_analysis.py`, `summarize_shap.py`, `persistence_screen.py` | `shap/summary/` | Pooled vs LODO TreeSHAP rankings; persistence screens; strict diagnostics |
| 7 | `render_figures.py` | `figures/` | figures of the four regimes, explanations and calibration |
| 8–9 | `geometry_leaf.py`, `render_geometry_pca.py` | `geometry_leaf/summary/`, `figures/` | geometry–leaf signatures; emotion-conditioned PCA |
| 10 | `failure_detection.py` | `failure_detection/` | confidence on unseen corpora; label-free error detection |
| 11–13 | `normalization_cv.py`, `target_speakers.py`, `summarize_adaptation.py` | `adaptation/`, `figures/` | feature normalization; added target speakers |
| 14 | `erdma_grouping_sensitivity.py` | `erdma_grouping/` | conservative ERD-MA grouping; label–file-name check |
| 15 | `paper_numbers_audit.py` | `paper_numbers/` | KEDAS confusion and sentence identification, per-repeat scores, MSP AUROC intervals, training sizes, validation folds of the search |

Protocol details (fold construction, bootstrap intervals, decision rules) are given in the Methods
section of the paper and in the header of each script.

## Configurations

`configs/speaker_independent/locked_hyperparameters.json` holds the nine configurations (four Within,
one Pooled, four LODO). They were selected from 24 candidates by five-fold cross-validation on the
development part of the recording-level split, with early stopping (100 rounds, at most 2,000
iterations); each LODO configuration was selected on its three source corpora only. The scripts and
selection summaries are in `provenance/hyperparameter_selection/`; they document the selection and
expect the intermediate files of that search, so they are not part of the runnable pipeline.

## Licence

Code: MIT (see `LICENSE`). The corpora remain under their providers' licences.

## Citation

Citation details will be added on publication.
