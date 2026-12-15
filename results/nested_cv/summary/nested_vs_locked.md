# Nested re-tuning vs locked models (speaker-level folds)

Nested repeats: [0]. Macro-F1.

| Regime | Source | Target | Nested | Locked | Difference |
|---|---|---|---|---|---|
| Cross | ERDMA | KEDAS | 0.261 | 0.254 | +0.007 |
| Cross | ERDMA | SAUDI | 0.478 | 0.455 | +0.022 |
| Cross | ERDMA | YSED | 0.373 | 0.378 | -0.004 |
| Cross | KEDAS | ERDMA | 0.324 | 0.314 | +0.010 |
| Cross | KEDAS | SAUDI | 0.322 | 0.334 | -0.012 |
| Cross | KEDAS | YSED | 0.264 | 0.270 | -0.006 |
| Cross | SAUDI | ERDMA | 0.367 | 0.374 | -0.007 |
| Cross | SAUDI | KEDAS | 0.301 | 0.296 | +0.005 |
| Cross | SAUDI | YSED | 0.321 | 0.312 | +0.008 |
| Cross | YSED | ERDMA | 0.332 | 0.303 | +0.029 |
| Cross | YSED | KEDAS | 0.283 | 0.274 | +0.009 |
| Cross | YSED | SAUDI | 0.324 | 0.302 | +0.022 |
| LODO | OTHER_3 | ERDMA | 0.394 | 0.382 | +0.012 |
| LODO | OTHER_3 | KEDAS | 0.302 | 0.299 | +0.003 |
| LODO | OTHER_3 | SAUDI | 0.512 | 0.479 | +0.033 |
| LODO | OTHER_3 | YSED | 0.341 | 0.330 | +0.011 |
| LODO | combined | ALL_4 | 0.350 | 0.344 | +0.005 |
| Pooled | ALL_4 | ERDMA | 0.576 | 0.609 | -0.033 |
| Pooled | ALL_4 | KEDAS | 0.884 | 0.884 | -0.001 |
| Pooled | ALL_4 | SAUDI | 0.587 | 0.550 | +0.037 |
| Pooled | ALL_4 | YSED | 0.660 | 0.654 | +0.006 |
| Pooled | combined | ALL_4 | 0.777 | 0.782 | -0.005 |
| Within | ERDMA | ERDMA | 0.533 | 0.597 | -0.063 |
| Within | KEDAS | KEDAS | 0.901 | 0.904 | -0.003 |
| Within | SAUDI | SAUDI | 0.601 | 0.575 | +0.026 |
| Within | YSED | YSED | 0.727 | 0.734 | -0.007 |
| Within_KEDAS_sent1to2 | KEDAS | KEDAS | 0.126 | 0.123 | +0.003 |
| Within_KEDAS_sent2to1 | KEDAS | KEDAS | 0.136 | 0.133 | +0.002 |
| Within_KEDAS_sentence_disjoint | both directions | KEDAS | 0.131 | 0.128 | +0.003 |

Largest absolute difference: 0.063; median 0.007.
