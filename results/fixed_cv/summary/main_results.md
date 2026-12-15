# Main results - speaker-level 5-fold CV, locked models

Macro-F1 [95% speaker-bootstrap CI]; KEDAS Within and Pooled are speaker- and sentence-disjoint.

| Target | Recordings | Within | Incoming Cross (mean of 3) | Pooled | LODO |
|---|---|---|---|---|---|
| SAUDI | 172 | 0.575 [0.503, 0.639] | 0.364 | 0.550 [0.471, 0.614] | 0.479 [0.410, 0.545] |
| YSED | 1188 | 0.734 [0.688, 0.776] | 0.320 | 0.654 [0.608, 0.698] | 0.330 [0.299, 0.355] |
| ERDMA | 1267 | 0.597 [0.527, 0.653] | 0.330 | 0.609 [0.547, 0.657] | 0.382 [0.311, 0.438] |
| KEDAS | 4000 | 0.128 [0.120, 0.136] | 0.275 | 0.164 [0.155, 0.174] | 0.299 [0.285, 0.313] |

| Scope | Regime | Macro-F1 | Accuracy | ECE | Equal-corpus mean Macro-F1 |
|---|---|---|---|---|---|
| All four corpora | Pooled | 0.347 [0.318, 0.372] | 0.349 [0.321, 0.375] | 0.378 [0.352, 0.403] | 0.494 |
| All four corpora | LODO | 0.344 [0.326, 0.361] | 0.344 [0.327, 0.361] | 0.314 [0.295, 0.333] | 0.372 |
| Without KEDAS | Pooled | 0.625 [0.589, 0.660] | 0.626 [0.589, 0.664] | 0.102 [0.074, 0.134] | 0.604 |
| Without KEDAS | LODO | 0.369 [0.332, 0.402] | 0.376 [0.336, 0.415] | 0.302 [0.259, 0.345] | 0.397 |

Per-target accuracy and ECE with CIs: summary_metrics.csv (view = main).
