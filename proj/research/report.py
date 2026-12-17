import pandas as pd
M=pd.read_csv('results_final/metrics.csv')
def table(c): 
    t=M.pivot(index='lead_h',columns='model',values=c)[['persistence','climatology','ridge','ExtraTrees','XGBoost','LSTM','Transformer','ensemble']]
    return '\n'.join(['| lead h | '+' | '.join(t.columns)+' |','|'+'---|'*(len(t.columns)+1)]+[f'| {i} | '+' | '.join(f'{v:.0f}' for v in r)+' |' for i,r in t.iterrows()])
E=M[M.model=='ensemble'][['lead_h','n','storms','mean_km','median_km','rmse_km','p90_km','max_km','pct_within_50km','mae_lat','mae_lon']]
et='\n'.join(['| '+' | '.join(E.columns)+' |','|'+'---|'*len(E.columns)]+['| '+' | '.join(f'{v:g}' for v in r)+' |' for r in E.astype(float).values])
open('REPORT.md','w').write(f"""# Cyclone track prediction: technical report
## Method
- Data: IMD best tracks 1982-2026, corrected loader (`src/prep_common.py`).
- Train: storms before 2022. Test: 2022-2026. Every model is scored on the same samples (previous 6 h position required).
- Learned models predict the correction to straight-line motion (persistence). Settings were fixed in advance.
- Ensemble = average of ridge, ExtraTrees and XGBoost. LSTM and Transformer use the last 4 observations.
- ERA5 was **not** used: it has not been downloaded, so no ERA5 result exists.

## Mean track error (km)
{table('mean_km')}

## Ensemble detail
{et}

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
""")
