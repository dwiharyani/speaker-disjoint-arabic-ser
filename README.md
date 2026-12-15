# Paper 1 — Integrated Gradients Visualization Pack

This pack contains a **reusable and style-locked visualization workflow** for the Stage-102 XLS-R Integrated Gradients results.

It is designed for the outputs produced by your last two jobs:
- `ig102_saudi_full`
- `ig102_full` (array jobs for the remaining corpora)

So in practice, this pack expects the final Stage-102 results for:
- SAUDI
- YSED
- ERDMA
- KEDAS

---

## Expected input files
For each corpus, the scripts expect these two files:
- `ig_recording_summary.csv`
- `ig_profiles_100bins.csv`

The loader searches recursively under `stage_root`, so you do **not** need to hardcode each file path if your folder structure is slightly different.

Typical use:

```bash
python run_all.py \
  --stage-root /project/g202527350/xai_ser/results/paper1/stage102_xlsr_integrated_gradients_v1 \
  --output-dir /project/g202527350/xai_ser/results/paper1/stage102_xlsr_integrated_gradients_v1/paper_figures
```

---

## Figure list

### A. Dataset / performance overview
High-level overview of:
- corpus size
- accuracy
- attribution concentration
- top-10 mass
- top-20 mass

### B. Metric distributions
Distribution plots for:
- convergence delta
- entropy
- concentration
- top-10 mass
- top-20 mass
split by corpus and correctness.

### C. Correct vs incorrect temporal profiles
Mean temporal IG profiles (100 bins) for correct vs incorrect predictions.

### D. Emotion-wise profile lines
Mean absolute IG profile across 100 bins for each emotion, faceted by corpus.

### E. Temporal focus summary
Which emotion/corpus combinations are more concentrated or diffuse.

### F. Temporal signature heatmap  **(strong paper figure)**
Heatmap of mean IG profiles for every corpus-emotion combination.

### G. Geometry / embedding map  **(strong paper figure)**
2D embedding of per-recording IG profiles using PCA (or UMAP if available).
Shows whether profiles cluster by emotion/corpus/correctness.

### H. Peak-window fingerprint bubble map  **(strong paper figure)**
Bubble-style temporal fingerprint inspired by the reference concept-token figure.
Shows which temporal regions dominate the attributions.

### I. Integrated dashboard
Publication-style summary figure combining temporal concentration, profiles, and error patterns.

---

## Color consistency
The style file locks the visual identity.

### Emotion colors (fixed)
- Angry   → `#D95F5F`
- Happy   → `#5AAE61`
- Neutral → `#5DA5DA`
- Sad     → `#9B7FD1`

### Corpus colors (fixed)
- SAUDI → `#C17C2F`
- YSED  → `#4C78A8`
- ERDMA → `#59A14F`
- KEDAS → `#B279A2`

Do **not** change these unless you intentionally want a new visual identity.

---

## Notes on the data structure
`ig_recording_summary.csv` is expected to contain recording-level metadata and summary metrics.

`ig_profiles_100bins.csv` is expected to contain:
- metadata columns:
  - `corpus`
  - `canonical_index`
  - `recording_key`
  - `true_label_id`
  - `predicted_label_id`
- profile columns:
  - `abs_bin_000 ... abs_bin_099`
  - `signed_bin_000 ... signed_bin_099`

---

## Recommended figure priority for the paper
If you want the most attractive / useful figures first, prioritize:
1. **Figure F** — temporal signature heatmap
2. **Figure G** — geometry / embedding map
3. **Figure H** — bubble fingerprint map
4. **Figure I** — integrated dashboard
5. **Figure C** — correct vs incorrect temporal profile

---

## Reuse rule
If later you generate new IG results with the same schema, reuse this exact pack:
- keep `style_ig.py`
- only change `--stage-root`
- rerun `run_all.py`

That will keep the figures visually consistent across experiments.
