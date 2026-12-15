# Failure detection: do label-free leaf affinities flag errors that softmax confidence misses?

Out-of-fold predictions on speaker-level folds (step 8). Main scope: SAUDI, YSED and ERD-MA. AUROC for detecting errors; 95% CIs from 1,000 speaker-cluster bootstrap resamples. Decision rules fixed in advance (see failure_detection.py). KEDAS is reported separately.

## Confidence collapse: AUROC on the same recordings, Pooled vs LODO

| Scope | Score | n | AUROC Pooled | AUROC LODO | Drop [95% CI] |
|---|---|---|---|---|---|
| main | MSP | 2,627 | 0.710 | 0.537 | +0.172 [+0.129, +0.216] |
| main | leaf | 2,627 | 0.558 | 0.564 | -0.006 [-0.050, +0.037] |
| SAUDI | MSP | 172 | 0.744 | 0.687 | +0.057 [-0.014, +0.132] |
| SAUDI | leaf | 172 | 0.707 | 0.725 | -0.018 [-0.075, +0.033] |
| YSED | MSP | 1,188 | 0.740 | 0.486 | +0.254 [+0.200, +0.310] |
| YSED | leaf | 1,188 | 0.584 | 0.519 | +0.065 [+0.018, +0.112] |
| ERDMA | MSP | 1,267 | 0.675 | 0.569 | +0.106 [+0.032, +0.176] |
| ERDMA | leaf | 1,267 | 0.515 | 0.585 | -0.069 [-0.152, +0.013] |
| KEDAS | MSP | 4,000 | 0.433 | 0.539 | -0.107 [-0.132, -0.080] |
| KEDAS | leaf | 4,000 | 0.436 | 0.488 | -0.051 [-0.075, -0.028] |

## Decisions (Pooled, main scope)

| Comparison | ΔAUROC [95% CI] | CI above 0 |
|---|---|---|
| MSP+leaf − MSP | -0.006 [-0.016, +0.004] | no |
| leaf − MSP | -0.152 [-0.193, -0.110] | no |
| margin − MSP | -0.004 [-0.009, +0.001] | no |

## Scores (Pooled, main scope; n = 2,627, errors = 1,030)

| Score | AUROC [95% CI] | AURC | Selective error at 50% | at 80% |
|---|---|---|---|---|
| MSP | 0.710 [0.673, 0.744] | 0.231 | 0.238 | 0.338 |
| margin | 0.706 [0.670, 0.738] | 0.232 | 0.241 | 0.342 |
| leaf | 0.558 [0.506, 0.609] | 0.315 | 0.366 | 0.391 |
| MSP+leaf | 0.704 [0.669, 0.736] | 0.243 | 0.243 | 0.337 |

## Per corpus (Pooled)

| Corpus | n | AUROC MSP | AUROC leaf | ΔAUROC leaf − MSP [95% CI] | ΔAUROC MSP+leaf − MSP [95% CI] |
|---|---|---|---|---|---|
| SAUDI | 172 | 0.744 | 0.707 | -0.036 [-0.129, +0.052] | -0.030 [-0.070, +0.004] |
| YSED | 1,188 | 0.740 | 0.584 | -0.156 [-0.203, -0.110] | -0.003 [-0.007, +0.001] |
| ERDMA | 1,267 | 0.675 | 0.515 | -0.160 [-0.233, -0.077] | -0.022 [-0.065, +0.013] |
| KEDAS (separate) | 4,000 | 0.433 | 0.436 | +0.003 [-0.020, +0.025] | +0.137 [+0.084, +0.184] |

## Decisions (LODO, main scope)

| Comparison | ΔAUROC [95% CI] | CI above 0 |
|---|---|---|
| MSP+leaf − MSP | +0.014 [-0.034, +0.054] | no |
| leaf − MSP | +0.027 [-0.021, +0.069] | no |
| margin − MSP | -0.005 [-0.011, +0.001] | no |

## Scores (LODO, main scope; n = 2,627, errors = 1,622)

| Score | AUROC [95% CI] | AURC | Selective error at 50% | at 80% |
|---|---|---|---|---|
| MSP | 0.537 [0.507, 0.570] | 0.599 | 0.593 | 0.601 |
| margin | 0.532 [0.502, 0.565] | 0.601 | 0.591 | 0.607 |
| leaf | 0.564 [0.512, 0.615] | 0.547 | 0.591 | 0.607 |
| MSP+leaf | 0.551 [0.502, 0.601] | 0.563 | 0.595 | 0.609 |

## Per corpus (LODO)

| Corpus | n | AUROC MSP | AUROC leaf | ΔAUROC leaf − MSP [95% CI] | ΔAUROC MSP+leaf − MSP [95% CI] |
|---|---|---|---|---|---|
| SAUDI | 172 | 0.687 | 0.725 | +0.038 [-0.038, +0.119] | -0.002 [-0.064, +0.059] |
| YSED | 1,188 | 0.486 | 0.519 | +0.033 [-0.012, +0.079] | +0.031 [-0.027, +0.092] |
| ERDMA | 1,267 | 0.569 | 0.585 | +0.016 [-0.070, +0.112] | -0.052 [-0.123, +0.028] |
| KEDAS (separate) | 4,000 | 0.539 | 0.488 | -0.052 [-0.068, -0.035] | +0.013 [-0.000, +0.026] |

Scores (all label-free): MSP = maximum softmax probability; margin = softmax top-1 − top-2; leaf = leaf-affinity margin of the predicted class; MSP+leaf = out-of-fold logistic regression (GroupKFold over speakers). AUROC 0.5 = no separation of errors from correct predictions.
