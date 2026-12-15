# Persistence screen and strict diagnostics (speaker-level explanations)

## Counts

| Screen | Unit | Rule | Count |
|---|---|---|---|
| Directed | 4,224 pair × emotion × descriptor rows | high source SHAP and high shift | 345 |
| Directed | 352 emotion–descriptor profiles | high–high in ≥ 6/12 directed pairs | 6 |
| Pooled | 2,112 pair × emotion × descriptor rows | high Pooled SHAP and high shift | 174 |
| Pooled | 352 emotion–descriptor profiles | high–high in ≥ 5/6 pairs | 5 |
| Strict | 352 emotion–descriptor profiles | persistent shift (|d| ≥ 0.8 in ≥ 4/6 pairs) | 31 |
| Strict | 352 emotion–descriptor profiles | + top-quartile shared Within SHAP | 13 |
| Strict | 352 emotion–descriptor profiles | + direction consistency ≥ 0.67 | 3 |

## Pooled persistent profiles

| Emotion | Descriptor | High–high pairs | Mean \|d\| | Pooled SHAP percentile |
|---|---|---|---|---|
| Angry | loudness_sma3_pctlrange0-2 | 5/6 | 1.137 | 0.932 |
| Angry | alphaRatioUV_sma3nz_amean | 5/6 | 1.210 | 0.977 |
| Neutral | loudness_sma3_stddevNorm | 5/6 | 1.023 | 0.932 |
| Neutral | slopeV500-1500_sma3nz_amean | 5/6 | 0.901 | 0.989 |
| Sad | slopeUV500-1500_sma3nz_amean | 5/6 | 1.216 | 0.943 |

## Strict diagnostics

| Emotion | Descriptor | Pairs with \|d\| ≥ 0.8 | Mean \|d\| | Direction consistency | Shared SHAP percentile |
|---|---|---|---|---|---|
| Angry | loudness_sma3_stddevNorm | 4/6 | 0.900 | 0.833 | 0.989 |
| Happy | slopeUV500-1500_sma3nz_amean | 4/6 | 1.144 | 0.833 | 0.966 |
| Sad | loudness_sma3_stddevNorm | 4/6 | 0.819 | 0.833 | 0.886 |

## The three diagnostics of the original analysis under the speaker-level screen

| Emotion | Descriptor | Pairs with \|d\| ≥ 0.8 | Mean \|d\| | Direction consistency | Shared SHAP percentile | Strict | Pooled high–high pairs |
|---|---|---|---|---|---|---|---|
| Angry | loudness_sma3_stddevNorm | 4/6 | 0.900 | 0.833 | 0.989 | yes | 4/6 |
| Happy | slopeUV500-1500_sma3nz_amean | 4/6 | 1.144 | 0.833 | 0.966 | yes | 4/6 |
| Sad | loudness_sma3_stddevNorm | 4/6 | 0.819 | 0.833 | 0.886 | yes | 4/6 |

The re-derived strict diagnostics are identical to the three of the original analysis.

## LODO tracking (re-derived diagnostics)

| Emotion | Descriptor | Target | Pooled rank | LODO rank | Rank change |
|---|---|---|---|---|---|
| Angry | loudness_sma3_stddevNorm | SAUDI | 2.000 | 3.000 | +1.000 |
| Angry | loudness_sma3_stddevNorm | ERDMA | 2.000 | 3.000 | +1.000 |
| Angry | loudness_sma3_stddevNorm | YSED | 1.000 | 7.000 | +6.000 |
| Angry | loudness_sma3_stddevNorm | KEDAS | 2.000 | 1.000 | -1.000 |
| Happy | slopeUV500-1500_sma3nz_amean | SAUDI | 2.000 | 2.000 | +0.000 |
| Happy | slopeUV500-1500_sma3nz_amean | ERDMA | 3.000 | 5.000 | +2.000 |
| Happy | slopeUV500-1500_sma3nz_amean | YSED | 3.000 | 2.000 | -1.000 |
| Happy | slopeUV500-1500_sma3nz_amean | KEDAS | 4.000 | 1.000 | -3.000 |
| Sad | loudness_sma3_stddevNorm | SAUDI | 3.000 | 4.000 | +1.000 |
| Sad | loudness_sma3_stddevNorm | ERDMA | 3.000 | 1.000 | -2.000 |
| Sad | loudness_sma3_stddevNorm | YSED | 3.000 | 8.000 | +5.000 |
| Sad | loudness_sma3_stddevNorm | KEDAS | 6.000 | 10.000 | +4.000 |

Mean absolute rank change: 2.250; in the Pooled top 20: 12/12; in the LODO top 20: 12/12.

Cohen's d on all recordings of each emotion; class-specific importance = mean |SHAP| of the true class over recordings of that emotion (out-of-fold, speaker-level folds, repeat 0, seed 42); percentiles are average ranks scaled to (0, 1].
