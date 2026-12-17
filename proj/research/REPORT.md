# Cyclone track prediction: technical report
## Method
- Data: IMD best tracks 1982-2026, corrected loader (`src/prep_common.py`).
- Train: storms before 2022. Test: 2022-2026. Every model is scored on the same samples (previous 6 h position required).
- Learned models predict the correction to straight-line motion (persistence). Settings were fixed in advance.
- Ensemble = average of ridge, ExtraTrees and XGBoost. LSTM and Transformer use the last 4 observations.
- ERA5 was **not** used: it has not been downloaded, so no ERA5 result exists.

## Mean track error (km)
| lead h | persistence | climatology | ridge | ExtraTrees | XGBoost | LSTM | Transformer | ensemble |
|---|---|---|---|---|---|---|---|---|
| 6 | 34 | 58 | 36 | 34 | 33 | 35 | 36 | 33 |
| 12 | 68 | 112 | 69 | 64 | 65 | 68 | 70 | 64 |
| 18 | 104 | 163 | 102 | 97 | 96 | 102 | 106 | 95 |
| 24 | 146 | 211 | 137 | 131 | 130 | 139 | 144 | 129 |
| 30 | 186 | 257 | 173 | 168 | 171 | 177 | 182 | 165 |
| 36 | 230 | 301 | 207 | 204 | 207 | 214 | 222 | 199 |
| 42 | 276 | 347 | 240 | 244 | 249 | 250 | 260 | 236 |
| 48 | 319 | 408 | 274 | 282 | 284 | 285 | 295 | 269 |

## Ensemble detail
| lead_h | n | storms | mean_km | median_km | rmse_km | p90_km | max_km | pct_within_50km | mae_lat | mae_lon |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 768 | 54 | 33.48 | 27.7 | 42.41 | 60.67 | 225.44 | 83.85 | 0.17 | 0.22 |
| 12 | 703 | 50 | 64.07 | 52.16 | 79.15 | 119.46 | 295.6 | 46.8 | 0.33 | 0.42 |
| 18 | 639 | 45 | 95.24 | 78.68 | 116.45 | 175.71 | 396.98 | 25.35 | 0.48 | 0.64 |
| 24 | 580 | 42 | 129 | 111.14 | 156.66 | 233.23 | 557.88 | 14.66 | 0.64 | 0.89 |
| 30 | 525 | 40 | 165.2 | 143.75 | 199.56 | 299.69 | 656.08 | 9.9 | 0.8 | 1.16 |
| 36 | 473 | 38 | 199.49 | 171.95 | 239.61 | 372.3 | 796.01 | 5.5 | 0.96 | 1.41 |
| 42 | 424 | 36 | 235.93 | 200.33 | 282.63 | 433.57 | 861.03 | 3.77 | 1.11 | 1.69 |
| 48 | 374 | 32 | 269.11 | 221.85 | 321.2 | 498.85 | 983.43 | 1.07 | 1.23 | 1.95 |

## Findings
- Ensemble vs straight-line motion (km, negative is better; 95% interval, storms resampled): 6 h -0.1 [-1.8, 1.4], 12 h -4.2 [-8.3, -0.8], 24 h -17.1 [-26.1, -9.8], 48 h -49.7 [-87.8, -17.5].
- At 6 h there is no measurable gain. From 12 h on the gain is consistent.
- LSTM and Transformer did not beat the simpler models. They were trained once, with one random seed and no tuning.
- A 25-50 km error is reached only around 6 h.

## Limits
- 2022-26 storms were also examined in earlier project experiments, so this is not a completely untouched test.
- The map and `actual_vs_predicted.csv` use the ensemble. The web app (`index.html`) is unchanged and still uses its own ridge models.
- Research demo, not an official warning.

## Next: ERA5
`python era5_download.py` (needs a free Copernicus CDS key), `python era5_features.py`, `python evaluate.py`.
The last step then compares all models with and without ERA5 on the same rows.
