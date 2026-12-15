# ERD-MA speaker grouping: sensitivity analysis

Main grouping gender + age + UserID: 68 groups; conservative grouping gender + age: 48 groups. The data article reports 83 speakers.

Under the main grouping, 0.508 of ERD-MA test recordings (mean over 3 repeats × 5 folds) share gender + age with a training-fold recording.

| Regime | Main grouping Macro-F1 [95% CI] | Conservative grouping Macro-F1 [95% CI] | Difference |
|---|---|---|---|
| Within (CatBoost) | 0.597 [0.528, 0.659] | 0.613 [0.532, 0.676] | +0.016 |
| Within 1-NN | 0.534 [0.470, 0.585] | 0.520 [0.445, 0.581] | -0.015 |
| Pooled, scored on ERD-MA | 0.609 [0.540, 0.662] | 0.616 [0.538, 0.684] | +0.007 |

Three repeats, seed 42, locked configurations; CIs from 1,000 bootstrap resamples of the conservative (gender + age) groups for both columns. LODO and Cross are unaffected by the ERD-MA grouping.

## Data checks

Emotion label (folder) × emotion prefix of the file name:

| Label | File-name prefix | Recordings |
|---|---|---|
| Angry | Angry | 268 |
| Angry | sad | 20 |
| Happy | Happy | 277 |
| Happy | Sad | 14 |
| Neutral | Happy | 26 |
| Neutral | Neutral | 312 |
| Sad | Sad | 341 |
| Sad | sad0 | 1 |
| Sad | sad1 | 1 |
| Sad | sad2 | 1 |
| Sad | sad3 | 1 |
| Sad | sad4 | 1 |
| Sad | sad5 | 1 |
| Sad | sad6 | 1 |
| Sad | sad7 | 1 |
| Sad | sad8 | 1 |

Recordings whose file-name prefix differs from their label: 69 of 1267.
File names with a random suffix (e.g. '-hVmHP1'): 7 (examples: <ERD-MA file>-CXvtPo, <ERD-MA file>-9FtGk0, <ERD-MA file>-hVmHP1, <ERD-MA file>-UjWCO4, <ERD-MA file>-jptLuR).
Exact duplicates of the 88-descriptor vector: 0 sets, 0 recordings; sets with different labels: 0; sets spanning different speaker groups: 0 (details in duplicates.csv).
