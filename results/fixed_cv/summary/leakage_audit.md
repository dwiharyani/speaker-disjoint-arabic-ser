# Leakage audit - identical locked models, recording-level vs speaker-level folds

Macro-F1 [95% speaker-bootstrap CI]

**Within**

| Target | Recording-level | Speaker-level | Difference |
|---|---|---|---|
| SAUDI | 0.578 [0.504, 0.650] | 0.575 [0.503, 0.635] | -0.004 |
| YSED | 0.788 [0.754, 0.822] | 0.734 [0.690, 0.776] | -0.054 |
| ERDMA | 0.933 [0.899, 0.952] | 0.597 [0.529, 0.654] | -0.336 |
| KEDAS | 0.900 [0.889, 0.909] | 0.904 [0.894, 0.914] | +0.004 |

**1-nearest-neighbour (no learning)**

| Target | Recording-level | Speaker-level | Difference |
|---|---|---|---|
| SAUDI | 0.543 [0.469, 0.611] | 0.532 [0.461, 0.589] | -0.011 |
| YSED | 0.645 [0.606, 0.683] | 0.579 [0.544, 0.614] | -0.066 |
| ERDMA | 0.918 [0.886, 0.937] | 0.534 [0.472, 0.583] | -0.384 |
| KEDAS | 0.670 [0.654, 0.684] | 0.693 [0.679, 0.706] | +0.023 |

**Pooled**

| Target | Recording-level | Speaker-level | Difference |
|---|---|---|---|
| SAUDI | 0.548 [0.467, 0.612] | 0.550 [0.474, 0.613] | +0.002 |
| YSED | 0.713 [0.681, 0.747] | 0.654 [0.609, 0.701] | -0.059 |
| ERDMA | 0.900 [0.858, 0.928] | 0.609 [0.541, 0.656] | -0.290 |
| KEDAS | 0.887 [0.876, 0.897] | 0.884 [0.873, 0.895] | -0.002 |

**LODO**

| Target | Recording-level | Speaker-level | Difference |
|---|---|---|---|
| SAUDI | 0.481 [0.408, 0.543] | 0.479 [0.404, 0.538] | -0.003 |
| YSED | 0.344 [0.318, 0.366] | 0.330 [0.304, 0.355] | -0.014 |
| ERDMA | 0.378 [0.312, 0.431] | 0.382 [0.310, 0.439] | +0.004 |
| KEDAS | 0.295 [0.281, 0.309] | 0.299 [0.285, 0.313] | +0.003 |

Cross, mean of 12 directions: recording-level 0.322, speaker-level 0.322
recording-level: Pooled 0.850 [0.837, 0.863] (ECE 0.027 [0.019, 0.035]), LODO 0.346 [0.329, 0.362] (ECE 0.311 [0.293, 0.329]); equal-corpus mean Pooled 0.762 vs LODO 0.375
speaker-level: Pooled 0.782 [0.761, 0.803] (ECE 0.018 [0.009, 0.030]), LODO 0.344 [0.325, 0.361] (ECE 0.314 [0.294, 0.335]); equal-corpus mean Pooled 0.674 vs LODO 0.372

**KEDAS, speaker-disjoint vs speaker- and sentence-disjoint**

| Regime | Speaker-disjoint | Speaker- and sentence-disjoint |
|---|---|---|
| Within | 0.904 [0.894, 0.914] | 0.128 [0.121, 0.136] |
| Pooled | 0.884 [0.873, 0.895] | 0.164 [0.155, 0.174] |
| LODO (target never seen) | 0.299 [0.285, 0.313] | - |
