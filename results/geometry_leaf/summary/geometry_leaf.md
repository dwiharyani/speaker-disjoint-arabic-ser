# Geometry, confidence and leaf affinity (speaker-level folds, out of fold)

Main analysis: SAUDI, YSED and ERD-MA scored by the Pooled models, 2,627 recordings (1,597 correct, 1,030 errors). KEDAS (4,000 recordings, 3,324 errors) is scored by the sentence-disjoint Pooled models, which perform below chance because sentence and emotion are confounded in KEDAS; it is reported separately so that it does not dominate the error anatomy.

## Table 6: signature crosswalk (Pooled; SAUDI, YSED, ERD-MA)

| Signature | n | Errors | Error rate [95% CI] | Median geometry margin | Median leaf margin | Median confidence margin |
|---|---|---|---|---|---|---|
| Neither | 861 | 116 | 0.135 [0.114, 0.159] | 0.715 | 0.074 | 0.772 |
| Geometry only | 346 | 31 | 0.090 [0.064, 0.124] | -0.272 | 0.021 | 0.755 |
| Leaf affinity only | 175 | 123 | 0.703 [0.631, 0.766] | 0.115 | -0.021 | 0.426 |
| Both | 1245 | 760 | 0.610 [0.583, 0.637] | -0.735 | -0.048 | 0.402 |

## Geometry × confidence strata (Pooled; SAUDI, YSED, ERD-MA)

| Stratum | n | Errors | Error rate [95% CI] | Median geometry margin | Median leaf margin | Median confidence margin |
|---|---|---|---|---|---|---|
| Reference geometry + confident | 1514 | 384 | 0.254 [0.232, 0.276] | 0.091 | 0.027 | 0.739 |
| Reference geometry + uncertain | 456 | 251 | 0.550 [0.505, 0.595] | -0.119 | -0.010 | 0.124 |
| Geometry risk + confident | 456 | 258 | 0.566 [0.520, 0.611] | -1.173 | -0.067 | 0.628 |
| Geometry risk + uncertain | 201 | 137 | 0.682 [0.614, 0.742] | -1.229 | -0.062 | 0.132 |

## Correct vs incorrect (Pooled; SAUDI, YSED, ERD-MA; Mann–Whitney U, two-sided)

| Margin | Median, correct | Median, error | p |
|---|---|---|---|
| Geometry | -0.001 | -0.450 | 1.408e-64 |
| Confidence (top-1 − top-2) | 0.702 | 0.362 | 3.931e-71 |
| Leaf affinity | 0.027 | -0.049 | 6.696e-206 |

## Signature crosswalk per corpus (Pooled)

| Corpus | Signature | n | Errors | Error rate [95% CI] |
|---|---|---|---|---|
| SAUDI | Neither | 75 | 12 | 0.160 [0.094, 0.259] |
| SAUDI | Geometry only | 23 | 5 | 0.217 [0.097, 0.419] (n < 30) |
| SAUDI | Leaf affinity only | 13 | 11 | 0.846 [0.578, 0.957] (n < 30) |
| SAUDI | Both | 61 | 43 | 0.705 [0.581, 0.804] |
| YSED | Neither | 420 | 52 | 0.124 [0.096, 0.159] |
| YSED | Geometry only | 177 | 17 | 0.096 [0.061, 0.148] |
| YSED | Leaf affinity only | 50 | 30 | 0.600 [0.462, 0.724] |
| YSED | Both | 541 | 306 | 0.566 [0.524, 0.607] |
| ERDMA | Neither | 366 | 52 | 0.142 [0.110, 0.182] |
| ERDMA | Geometry only | 146 | 9 | 0.062 [0.033, 0.113] |
| ERDMA | Leaf affinity only | 112 | 82 | 0.732 [0.643, 0.805] |
| ERDMA | Both | 643 | 411 | 0.639 [0.601, 0.675] |
| KEDAS | Neither | 368 | 81 | 0.220 [0.181, 0.265] |
| KEDAS | Geometry only | 151 | 53 | 0.351 [0.279, 0.430] |
| KEDAS | Leaf affinity only | 205 | 185 | 0.902 [0.854, 0.936] |
| KEDAS | Both | 3276 | 3005 | 0.917 [0.907, 0.926] |

## All four corpora together (Pooled; KEDAS included)

| Signature | n | Errors | Error rate [95% CI] | Median geometry margin | Median leaf margin | Median confidence margin |
|---|---|---|---|---|---|---|
| Neither | 1229 | 197 | 0.160 [0.141, 0.182] | 0.676 | 0.069 | 0.733 |
| Geometry only | 497 | 84 | 0.169 [0.139, 0.204] | -0.279 | 0.018 | 0.685 |
| Leaf affinity only | 380 | 308 | 0.811 [0.768, 0.847] | 0.144 | -0.027 | 0.416 |
| Both | 4521 | 3765 | 0.833 [0.822, 0.843] | -0.992 | -0.082 | 0.516 |

## Same crosswalk under LODO (target corpus unseen; SAUDI, YSED, ERD-MA)

| Signature | n | Errors | Error rate [95% CI] | Median geometry margin | Median leaf margin | Median confidence margin |
|---|---|---|---|---|---|---|
| Neither | 748 | 251 | 0.336 [0.303, 0.370] | 0.772 | 0.049 | 0.480 |
| Geometry only | 170 | 42 | 0.247 [0.188, 0.317] | -0.256 | 0.013 | 0.484 |
| Leaf affinity only | 212 | 177 | 0.835 [0.779, 0.879] | 0.164 | -0.014 | 0.481 |
| Both | 1497 | 1152 | 0.770 [0.748, 0.790] | -0.747 | -0.046 | 0.443 |

## Checks

- Leaf-value reconstruction of the raw CatBoost scores: maximum absolute difference 0.000e+00 over 35 models (layout: leaf-major).
- Trees per model: 1996–2000; every tree weighted 1/T.
- Class probabilities of the refit models vs step 1: maximum absolute difference 1.110e-16 (13,254/13,254 recordings matched).

Signatures: intrusion = geometry margin < 0, competing affinity = leaf margin < 0. Strata: lowest quartile of the geometry margin (risk) and of the confidence margin (uncertain), within the recordings of each table. Wilson 95% intervals; groups with n < 30 are flagged and should not be interpreted on their own.
