# Size-matched control - Pooled trained on as many recordings as LODO

Pooled (size-matched): random subset of the Pooled training data with exactly the LODO training size of that target, 3 draws (seeds 42/43/44) x fold repeats; KEDAS sentence-disjoint. Macro-F1 [95% speaker-bootstrap CI]; training sizes are medians over folds.

| Target | Pooled (full) | Pooled (size-matched) | LODO | Training n: Pooled / size-matched / LODO |
|---|---|---|---|---|
| SAUDI | 0.550 [0.471, 0.614] | 0.548 [0.476, 0.613] | 0.479 [0.410, 0.545] | 5292 / 5154 / 5154 |
| YSED | 0.654 [0.608, 0.698] | 0.647 [0.604, 0.686] | 0.330 [0.299, 0.355] | 5292 / 4357 / 4357 |
| ERDMA | 0.609 [0.547, 0.657] | 0.604 [0.546, 0.655] | 0.382 [0.311, 0.438] | 5263 / 4297 / 4297 |
| KEDAS | 0.164 [0.155, 0.174] | 0.154 [0.145, 0.163] | 0.299 [0.285, 0.313] | 3692 / 2092 / 2092 |

Without KEDAS (combined): Pooled 0.625 [0.589, 0.660], size-matched 0.620 [0.584, 0.654], LODO 0.369 [0.332, 0.402]
