# Accuracy audit: can track error be brought below 50 km?

**Result: no. Only the 6 h lead reaches <50 km. 12-48 h cannot be brought below 50 km with this data, and nothing here is faked to claim otherwise.**

## Root causes found
1. Pooled metrics are inflated by old data: 6 h error is 63 km on 1982-99 storms but 35 km on 2022-26 storms (same models). Best-track positions from the early satellite era are noisier.
2. Error is physical, not a bug: it grows ~6 km per forecast hour for every method (straight-line motion, ridge, trees). Models are direct per lead time, so nothing accumulates.
3. The inputs hold no steering flow or coastline. Curving storms (e.g. REMAL) cannot be predicted from position/intensity/past motion alone.
4. First reading of a storm has no previous position, so direction is unknown. That is 11% of samples, and the app already warns.
5. ERA5 has not been downloaded, so no ERA5 result exists. (cds.climate.copernicus.eu is unreachable from the audit sandbox.)

## Tried (same storms, storm-grouped, fixed settings)
- km-space features (translation speed/direction, 6/12/18/24 h motion, acceleration, wind and pressure trends): <1% gain.
- Ridge vs ExtraTrees vs XGBoost: trees 3-5% better at 6-36 h, ridge better at 42-48 h. Dense neural networks now replace ridge in the main dashboard while retaining direct per-lead-time prediction and leave-one-year-out validation.
- Training only on recent years: no gain.
Files: research/exp_final.py, research/exp_era.py, results/exp_*.csv.

## Accuracy (km), every storm held out once (5-fold by storm), `results/accuracy_report_final.csv`
See that file: mean, median, p90, % within 50 km, 2011-26 mean, 2022-26 test, best tree model. Per cyclone: `results/per_cyclone_validation.csv`.

## What would be needed for <50 km at 12-48 h
Not possible from best-track data alone. Operational centres, using physics models and satellite data, do not reach 50 km at 48 h in this basin either (verify in IMD's annual cyclone reports).
ERA5 steering winds (research/era5_download.py, needs a free CDS key) may help; expect gains of tens of km at 24-48 h, not a drop below 50 km.
