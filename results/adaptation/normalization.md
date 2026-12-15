# Feature normalization: does it close the Pooled–LODO gap?

Speaker-level folds (repeat 0, seed 42), locked configurations. raw = no normalization (step 8); corpus = z-score within corpus; speaker = z-score within speaker group (both label-free; the target's unlabeled recordings are used for its statistics). KEDAS Pooled = sentence-disjoint models.

## Emotions per speaker group

Speaker normalization removes a group's mean, so it is only meaningful when each group contains all four emotions; it is reported as valid when at least 90% of a corpus's recordings belong to such groups.

| Corpus | Groups | Groups with all four emotions | Share of recordings in such groups | Median emotions per group | Speaker normalization |
|---|---|---|---|---|---|
| ERDMA | 68 | 0 (0.000) | 0.000 | 1 | not valid |
| KEDAS | 500 | 500 (1.000) | 1.000 | 4 | valid |
| SAUDI | 108 | 0 (0.000) | 0.000 | 1 | not valid |
| YSED | 67 | 54 (0.806) | 0.895 | 4 | not valid |

## Results

| Corpus | Normalization | Pooled Macro-F1 [95% CI] | LODO Macro-F1 [95% CI] | Gap | Pooled ECE | LODO ECE | LODO MSP AUROC |
|---|---|---|---|---|---|---|---|
| SAUDI | raw | 0.554 [0.462, 0.628] | 0.489 [0.408, 0.561] | +0.066 | 0.126 | 0.177 | 0.687 |
| SAUDI | corpus | 0.589 [0.506, 0.668] | 0.412 [0.334, 0.482] | +0.177 | 0.070 | 0.198 | 0.671 |
| SAUDI | speaker (not valid) | 0.385 [0.313, 0.453] | 0.222 [0.173, 0.271] | +0.163 | 0.134 | 0.433 | 0.599 |
| YSED | raw | 0.657 [0.611, 0.702] | 0.329 [0.300, 0.356] | +0.328 | 0.078 | 0.374 | 0.486 |
| YSED | corpus | 0.705 [0.665, 0.742] | 0.366 [0.340, 0.392] | +0.339 | 0.049 | 0.271 | 0.609 |
| YSED | speaker (not valid) | 0.752 [0.719, 0.786] | 0.438 [0.411, 0.465] | +0.314 | 0.035 | 0.187 | 0.661 |
| ERDMA | raw | 0.569 [0.498, 0.625] | 0.400 [0.327, 0.462] | +0.169 | 0.165 | 0.247 | 0.569 |
| ERDMA | corpus | 0.574 [0.507, 0.640] | 0.448 [0.361, 0.526] | +0.126 | 0.160 | 0.205 | 0.609 |
| ERDMA | speaker (not valid) | 0.300 [0.260, 0.334] | 0.261 [0.228, 0.294] | +0.039 | 0.339 | 0.430 | 0.534 |
| KEDAS | raw | 0.166 [0.156, 0.176] | 0.297 [0.282, 0.311] | -0.131 | 0.558 | 0.325 | 0.539 |
| KEDAS | corpus | 0.161 [0.151, 0.170] | 0.343 [0.330, 0.357] | -0.182 | 0.563 | 0.268 | 0.588 |
| KEDAS | speaker | 0.307 [0.294, 0.322] | 0.411 [0.395, 0.428] | -0.104 | 0.348 | 0.160 | 0.613 |

## Mean over SAUDI, YSED and ERD-MA (equal corpus weight)

| Normalization | Pooled Macro-F1 | LODO Macro-F1 | Gap | LODO ECE | LODO MSP AUROC |
|---|---|---|---|---|---|
| raw | 0.593 | 0.406 | +0.188 | 0.266 | 0.580 |
| corpus | 0.623 | 0.409 | +0.214 | 0.225 | 0.630 |

Speaker normalization is left out of the mean because it is not valid for every corpus; see the per-corpus rows.
