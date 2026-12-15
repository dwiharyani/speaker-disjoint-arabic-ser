# Supplementary numbers
## 1. Corpus design and groups (after duplicate removal)
### 1a. KEDAS: recordings per emotion x sentence code
| emotion | 1 | 2 |
|---|---|---|
| Angry | 500 | 500 |
| Happy | 500 | 500 |
| Neutral | 500 | 500 |
| Sad | 500 | 500 |

Speakers per emotion x sentence:
| emotion | 1 | 2 |
|---|---|---|
| Angry | 500 | 500 |
| Happy | 500 | 500 |
| Neutral | 500 | 500 |
| Sad | 500 | 500 |

KEDAS recordings per speaker: min 8, max 8, speakers 500

### 1b. Groups per corpus
| corpus | recordings | groups | median_emotions_per_group | share_recordings_in_4emotion_groups | emotion_counts |
|---|---|---|---|---|---|
| SAUDI | 172 | 108 | 1.000 | 0.000 | 68/31/36/37 |
| YSED | 1188 | 67 | 4.000 | 0.895 | 286/294/305/303 |
| ERDMA | 1267 | 68 | 1.000 | 0.000 | 288/291/338/350 |
| KEDAS | 4000 | 500 | 4.000 | 1.000 | 1000/1000/1000/1000 |

### 1c. SAUDI clip numbers shared by more than one emotion: 28 of 39 clip numbers; 159 of 172 recordings

### 1d. Excluded recordings
columns: ['corpus', 'sample_key', 'original_id', 'emotion', 'group_id', 'original_split', 'reason', 'kept_sample_key', 'set_size', 'set_groups', 'set_splits']
| corpus | reason | n |
|---|---|---|
| ERDMA | exact copy | 33 |

Manifest rows per corpus before exclusion: {'KEDAS': 4000, 'ERDMA': 1300, 'YSED': 1188, 'SAUDI': 172}

## 2. Per-repeat Macro-F1 under the main protocol, seed 42
| regime | target | rep0 | rep1 | rep2 | mean | sd_repeats |
|---|---|---|---|---|---|---|
| LODO | ERDMA | 0.400 | 0.371 | 0.375 | 0.382 | 0.016 |
| LODO | KEDAS | 0.297 | 0.297 | 0.302 | 0.299 | 0.003 |
| LODO | SAUDI | 0.489 | 0.476 | 0.472 | 0.479 | 0.009 |
| LODO | YSED | 0.329 | 0.331 | 0.330 | 0.330 | 0.001 |
| Pooled | ERDMA | 0.569 | 0.654 | 0.604 | 0.609 | 0.043 |
| Pooled | KEDAS | 0.166 | 0.162 | 0.165 | 0.164 | 0.002 |
| Pooled | SAUDI | 0.554 | 0.555 | 0.540 | 0.550 | 0.009 |
| Pooled | YSED | 0.657 | 0.653 | 0.653 | 0.654 | 0.002 |
| Within | ERDMA | 0.558 | 0.639 | 0.593 | 0.597 | 0.041 |
| Within | KEDAS | 0.129 | 0.125 | 0.130 | 0.128 | 0.003 |
| Within | SAUDI | 0.597 | 0.541 | 0.586 | 0.575 | 0.030 |
| Within | YSED | 0.731 | 0.736 | 0.735 | 0.734 | 0.003 |
| Pooled | ALL_4 pooled predictions | 0.340 | 0.354 | 0.346 | 0.347 | 0.007 |
| Pooled | NON_KEDAS pooled predictions | 0.606 | 0.647 | 0.623 | 0.625 | 0.020 |
| LODO | ALL_4 pooled predictions | 0.346 | 0.342 | 0.345 | 0.344 | 0.002 |
| LODO | NON_KEDAS pooled predictions | 0.379 | 0.365 | 0.365 | 0.369 | 0.008 |


Speaker-level Pooled/LODO by model seed (mean over repeats; KEDAS Pooled here is speaker-disjoint only):
| regime | target | seed | macro_f1 |
|---|---|---|---|
| LODO | ERDMA | 42 | 0.382 |
| LODO | ERDMA | 43 | 0.374 |
| LODO | ERDMA | 44 | 0.379 |
| LODO | KEDAS | 42 | 0.299 |
| LODO | KEDAS | 43 | 0.298 |
| LODO | KEDAS | 44 | 0.302 |
| LODO | SAUDI | 42 | 0.479 |
| LODO | SAUDI | 43 | 0.481 |
| LODO | SAUDI | 44 | 0.483 |
| LODO | YSED | 42 | 0.330 |
| LODO | YSED | 43 | 0.334 |
| LODO | YSED | 44 | 0.338 |
| Pooled | ERDMA | 42 | 0.609 |
| Pooled | ERDMA | 43 | 0.609 |
| Pooled | ERDMA | 44 | 0.617 |
| Pooled | KEDAS | 42 | 0.884 |
| Pooled | KEDAS | 43 | 0.885 |
| Pooled | KEDAS | 44 | 0.884 |
| Pooled | SAUDI | 42 | 0.550 |
| Pooled | SAUDI | 43 | 0.551 |
| Pooled | SAUDI | 44 | 0.553 |
| Pooled | YSED | 42 | 0.654 |
| Pooled | YSED | 43 | 0.661 |
| Pooled | YSED | 44 | 0.661 |

## 3. KEDAS confusion matrices, row-normalized, seed 42
### Within_KEDAS_sent - all directions (n = 12000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.354 | 0.048 | 0.350 | 0.247 |
| Happy | 0.108 | 0.017 | 0.445 | 0.430 |
| Neutral | 0.336 | 0.411 | 0.003 | 0.249 |
| Sad | 0.263 | 0.308 | 0.276 | 0.153 |

### Within_KEDAS_sent - Within_KEDAS_sent1to2 (n = 6000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.333 | 0.084 | 0.225 | 0.357 |
| Happy | 0.023 | 0.025 | 0.777 | 0.175 |
| Neutral | 0.621 | 0.065 | 0.002 | 0.313 |
| Sad | 0.071 | 0.548 | 0.248 | 0.133 |

### Within_KEDAS_sent - Within_KEDAS_sent2to1 (n = 6000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.375 | 0.012 | 0.475 | 0.137 |
| Happy | 0.193 | 0.009 | 0.112 | 0.686 |
| Neutral | 0.052 | 0.758 | 0.004 | 0.186 |
| Sad | 0.455 | 0.069 | 0.303 | 0.173 |

Dominant predicted class per repeat x direction (stability):
| regime | rep | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|---|
| Within_KEDAS_sent1to2 | 0 | Angry 0.35 | Neutral 0.77 | Angry 0.62 | Happy 0.55 |
| Within_KEDAS_sent1to2 | 1 | Sad 0.37 | Neutral 0.78 | Angry 0.63 | Happy 0.55 |
| Within_KEDAS_sent1to2 | 2 | Sad 0.36 | Neutral 0.77 | Angry 0.61 | Happy 0.54 |
| Within_KEDAS_sent2to1 | 0 | Neutral 0.46 | Sad 0.68 | Happy 0.75 | Angry 0.45 |
| Within_KEDAS_sent2to1 | 1 | Neutral 0.49 | Sad 0.69 | Happy 0.76 | Angry 0.46 |
| Within_KEDAS_sent2to1 | 2 | Neutral 0.47 | Sad 0.69 | Happy 0.76 | Angry 0.46 |

### Pooled_KEDAS_sent - all directions (n = 12000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.433 | 0.042 | 0.312 | 0.213 |
| Happy | 0.114 | 0.035 | 0.490 | 0.361 |
| Neutral | 0.304 | 0.418 | 0.017 | 0.260 |
| Sad | 0.207 | 0.258 | 0.353 | 0.182 |

### Pooled_KEDAS_sent - Pooled_KEDAS_sent1to2 (n = 6000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.396 | 0.078 | 0.191 | 0.335 |
| Happy | 0.046 | 0.037 | 0.762 | 0.155 |
| Neutral | 0.569 | 0.073 | 0.021 | 0.338 |
| Sad | 0.044 | 0.470 | 0.352 | 0.134 |

### Pooled_KEDAS_sent - Pooled_KEDAS_sent2to1 (n = 6000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.470 | 0.006 | 0.432 | 0.092 |
| Happy | 0.181 | 0.033 | 0.217 | 0.568 |
| Neutral | 0.039 | 0.764 | 0.014 | 0.183 |
| Sad | 0.369 | 0.046 | 0.354 | 0.231 |

Dominant predicted class per repeat x direction (stability):
| regime | rep | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|---|
| Pooled_KEDAS_sent1to2 | 0 | Angry 0.40 | Neutral 0.77 | Angry 0.58 | Happy 0.47 |
| Pooled_KEDAS_sent1to2 | 1 | Angry 0.39 | Neutral 0.76 | Angry 0.56 | Happy 0.48 |
| Pooled_KEDAS_sent1to2 | 2 | Angry 0.40 | Neutral 0.76 | Angry 0.57 | Happy 0.47 |
| Pooled_KEDAS_sent2to1 | 0 | Angry 0.48 | Sad 0.57 | Happy 0.77 | Angry 0.37 |
| Pooled_KEDAS_sent2to1 | 1 | Angry 0.47 | Sad 0.56 | Happy 0.76 | Angry 0.37 |
| Pooled_KEDAS_sent2to1 | 2 | Angry 0.46 | Sad 0.57 | Happy 0.77 | Neutral 0.37 |

### LODO - all directions (n = 12000, all repeats pooled; rows = true, cells = share of row)
| true_emotion | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|
| Angry | 0.336 | 0.041 | 0.437 | 0.186 |
| Happy | 0.115 | 0.074 | 0.530 | 0.281 |
| Neutral | 0.061 | 0.030 | 0.621 | 0.288 |
| Sad | 0.065 | 0.036 | 0.638 | 0.261 |

Dominant predicted class per repeat x direction (stability):
| regime | rep | Angry | Happy | Neutral | Sad |
|---|---|---|---|---|---|
| LODO | 0 | Neutral 0.44 | Neutral 0.53 | Neutral 0.61 | Neutral 0.63 |
| LODO | 1 | Neutral 0.43 | Neutral 0.52 | Neutral 0.62 | Neutral 0.65 |
| LODO | 2 | Neutral 0.44 | Neutral 0.54 | Neutral 0.63 | Neutral 0.64 |

## 4. 1-NN neighbours: share whose nearest training recording is from the same group
| folds | corpus | n | nn_same_group | nn_same_emotion |
|---|---|---|---|---|
| recording | SAUDI | 172 | 0.000 | 0.593 |
| recording | YSED | 1188 | 0.418 | 0.641 |
| recording | ERDMA | 1267 | 0.775 | 0.916 |
| recording | KEDAS | 4000 | 0.072 | 0.672 |
| speaker | SAUDI | 172 | 0.000 | 0.628 |
| speaker | YSED | 1188 | 0.000 | 0.570 |
| speaker | ERDMA | 1267 | 0.000 | 0.504 |
| speaker | KEDAS | 4000 | 0.000 | 0.690 |

## 5. Training-set sizes per target, speaker-level folds, first repeat
| target | pooled_train_mean | lodo_train_mean | target_share_of_pooled |
|---|---|---|---|
| SAUDI | 5301.600 | 5164.000 | 0.026 |
| YSED | 5301.600 | 4351.200 | 0.179 |
| ERDMA | 5301.600 | 4288.000 | 0.191 |
| KEDAS | 5301.600 | 2101.600 | 0.604 |

## 6. Validation folds of the hyperparameter search: do they separate speakers?
### SAUDI: split columns in the feature file = ['outer_split', 'acoustic_cv_fold']
- outer_split: {'development': 146, 'test': 26}
- acoustic_cv_fold: {0.0: 30, 1.0: 29, 2.0: 29, 3.0: 29, 4.0: 29, nan: 26}
- outer_split vs original_split: {'dev': {'development': 146, 'test': 0}, 'test': {'development': 0, 'test': 26}}
- groups in more than one acoustic_cv_fold: 38 of 101; share of recordings in such groups: 0.521
- acoustic_cv_fold defined for outer_split: {'development': 146}
- groups shared by development and test parts of outer_split: 19 of 26 test groups

### YSED: split columns in the feature file = ['outer_split', 'acoustic_cv_fold']
- outer_split: {'dev': 1009, 'test': 179}
- acoustic_cv_fold: {-1: 179, 0: 202, 1: 202, 2: 202, 3: 202, 4: 201}
- outer_split vs original_split: {'dev': {'dev': 1009, 'test': 0}, 'test': {'dev': 0, 'test': 179}}
- groups in more than one acoustic_cv_fold: 66 of 67; share of recordings in such groups: 0.999
- acoustic_cv_fold defined for outer_split: {'dev': 1009, 'test': 179}
- groups shared by development and test parts of outer_split: 64 of 64 test groups

### ERDMA: split columns in the feature file = ['outer_split', 'acoustic_cv_fold']
- outer_split: {'dev': 1105, 'test': 195}
- acoustic_cv_fold: {-1: 195, 0: 221, 1: 223, 2: 220, 3: 221, 4: 220}
- outer_split vs original_split: {'dev': {'dev': 1105, 'test': 0}, 'test': {'dev': 0, 'test': 195}}
- groups in more than one acoustic_cv_fold: 68 of 68; share of recordings in such groups: 1.000
- acoustic_cv_fold defined for outer_split: {'dev': 1105, 'test': 195}
- groups shared by development and test parts of outer_split: 58 of 58 test groups

### KEDAS: split columns in the feature file = ['outer_split', 'acoustic_cv_fold']
- outer_split: {'dev': 3400, 'test': 600}
- acoustic_cv_fold: {-1: 600, 0: 680, 1: 680, 2: 680, 3: 680, 4: 680}
- outer_split vs original_split: {'dev': {'dev': 3400, 'test': 0}, 'test': {'dev': 0, 'test': 600}}
- groups in more than one acoustic_cv_fold: 500 of 500; share of recordings in such groups: 1.000
- acoustic_cv_fold defined for outer_split: {'dev': 3400, 'test': 600}
- groups shared by development and test parts of outer_split: 355 of 355 test groups

## 7. Leaf affinity: error counts and agreement of the leaf argmax with the prediction
regimes in file: ['LODO@ERDMA', 'LODO@KEDAS', 'LODO@SAUDI', 'LODO@YSED', 'Pooled', 'Pooled_KEDAS_sent1to2', 'Pooled_KEDAS_sent2to1']
| regime | scope | n | errors | errors_with_negative_leaf_margin | recordings_with_negative_geometry_margin | leaf_argmax_equals_prediction | leaf_argmax_equals_prediction_errors |
|---|---|---|---|---|---|---|---|
| LODO | SAUDI+YSED+ERDMA | 2627 | 1622 | 1329 | 1667 | 0.606 | 0.596 |
| Pooled | SAUDI+YSED+ERDMA | 2627 | 1030 | 883 | 1591 | 0.654 | 0.639 |
| LODO | KEDAS | 4000 | 2721 | 2439 | 2872 | 0.738 | 0.750 |
| Pooled_KEDAS_sent1to2 | KEDAS | 2000 | 1704 | 1619 | 1743 | 0.654 | 0.671 |
| Pooled_KEDAS_sent2to1 | KEDAS | 2000 | 1620 | 1571 | 1684 | 0.638 | 0.652 |


## 8. MSP AUROC for error detection with speaker-cluster bootstrap CI, first repeat, seed 42
| scope | n | pooled_auroc | pooled_lo | pooled_hi | lodo_auroc | lodo_lo | lodo_hi | drop | drop_lo | drop_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| SAUDI | 172 | 0.744 | 0.666 | 0.821 | 0.687 | 0.607 | 0.760 | 0.057 | -0.013 | 0.132 |
| YSED | 1188 | 0.740 | 0.711 | 0.773 | 0.486 | 0.443 | 0.526 | 0.254 | 0.198 | 0.312 |
| ERDMA | 1267 | 0.675 | 0.612 | 0.735 | 0.569 | 0.507 | 0.630 | 0.106 | 0.038 | 0.177 |
| KEDAS | 4000 | 0.433 | 0.409 | 0.457 | 0.539 | 0.521 | 0.557 | -0.107 | -0.132 | -0.080 |
| SAUDI+YSED+ERDMA | 2627 | 0.710 | 0.675 | 0.742 | 0.537 | 0.507 | 0.569 | 0.172 | 0.129 | 0.215 |


## 9. Do the 88 descriptors identify the KEDAS sentence? Speaker-grouped 5-fold, logistic regression
| subset | n | accuracy | chance |
|---|---|---|---|
| Angry | 1000 | 0.941 | 0.500 |
| Happy | 1000 | 0.981 | 0.500 |
| Neutral | 1000 | 0.995 | 0.500 |
| Sad | 1000 | 0.959 | 0.500 |
| all emotions (8 emotion x sentence classes) | 4000 | 0.885 | 0.125 |

