# Cyclone Prediction and Alert Responsive Management System (demo)

## Run
Open `index.html` in Chrome or Edge (internet needed for map tiles and ERA5/ECMWF data). Login: any username and password.

## What the data is
- **Historical Data tab**: every best-track row that has a latitude and longitude: **7,451 rows in 421 systems**, in the original Excel order,
  with the Excel sheet and row number (`data/all_observations.csv`). Blank values stay blank; nothing is estimated.
- **Prediction / 8 km search / training**: **7,185 rows in 419 systems**: rows need a wind value, a plausible position (0–40 °N, 40–110 °E)
  and a verified timestamp. Nothing is deleted from the Historical tab.

## Corrections in this version (`src/prep_common.py`)
- **System names** are taken only from the same system. Before, a blank name inherited the previous cyclone's name (329 of 421 systems have no name in the file).
- **Re-used serial numbers** are split into separate systems (10 cases, e.g. 1992-3 and 1992-3b); before they were merged into one track spanning months.
- **Timestamps**: 87 rows were repaired only where unambiguous (day/month swapped, wrong year, missing day rollover); each repair is written in the `fix` column of `all_observations.csv`.
  **38 rows could not be verified** and are marked ⚑ in the Historical tab; they are excluded from training and search, not deleted.
- **9 position jumps over 100 km/h** are kept in the data but excluded from training; 1 position outside the region (1989-8, 40.8 °N) is flagged.
- **Pressure**: the recorded central pressure and recorded pressure drop are shown (positive). They are labelled "estimated" only when the file has no value.
  Estimates use 1004 hPa ambient, the median of (central pressure + pressure drop) in this workbook, not 1010.

## ERA5 / ECMWF environment
- Environment data is fetched **for the date and hour of the observation**. Old dates use the **ERA5 reanalysis** (Open-Meteo archive), labelled
  "ERA5 reanalysis (historical, not live)". Dates in the last 7 days use ECMWF IFS. Future dates are refused. If the fetch fails the app says so and still predicts from recorded values.
- ERA5 is on a ~30 km grid, so it understates the cyclone core (e.g. 10.9 kt where the record says 25 kt). Wind Direction (blowing **from**) comes from ERA5/ECMWF only;
  Storm Movement (**toward**) is the track direction. They are separate cards.
- **Fetch ERA5 & Predict Track** uses the recorded best-track values if a record exists within the search radius and ±3 h; otherwise ERA5 grid values.
  Without a previous position the model cannot know the direction of motion and the page warns that the track is typical drift, not a forecast.

## Pipeline
`src/prep_common.py` (loader) → `src/prep.py` (+ `src/dataset.py`: cleaned CSV, training sets for 8 lead times, leave-one-year-out accuracy, dense neural-network models, `data.json`) → `src/prep_tracks.py` (full history) → `src/build.py` (`index.html`).
Rebuild: `pip install pandas numpy openpyxl matplotlib` then `cd src && python prep.py && python prep_tracks.py && python build.py`

## Forecast: 0 to 48 h every 6 hours
Nine positions (0, 6, 12, 18, 24, 30, 36, 42, 48 h). Each lead time has its own direct dense neural-network model (no chaining), predicting latitude, longitude, wind,
central pressure and pressure drop. Inputs: lat, lon, wind, pressure drop, season, previous 6 h and 12 h motion, 6 h wind and pressure-drop tendencies.
- The table shows lat/lon, central pressure (hPa), pressure drop (hPa), wind speed (km/h), movement direction (degrees toward) and the ERA5/ECMWF
  10 m wind direction (degrees from) at each forecast point and valid time.
- **Hindcast comparison**: for a historical best-track point the page uses a model trained **without that storm's year** and draws the actual IMD track,
  the actual position at each interval and the error in km (CSV: `forecast_0_48h.csv`).
- 0 h is the input position, so its error is 0 by definition.
- Wind **direction** is not predicted by a model (the best-track file has none). Movement direction is predicted; ERA5/ECMWF wind direction is displayed at the forecast points.

## Accuracy by interval (leave-one-year-out, 1982-2026): `results/accuracy_by_interval.csv`, `results/error_by_interval.png`
| Lead | Mean error km | Within 50 km | Straight-line km | 2024-26 test km | Wind MAE km/h | Pressure MAE hPa |
|---|---|---|---|---|---|---|
| 6 h | 50.8 | 62% | 55.4 | 39.0 | 6.6 | 2.0 |
| 12 h | 88.6 | 29% | 103.6 | 76.1 | 11.7 | 3.7 |
| 18 h | 126.8 | 15% | 153.5 | 113.7 | 16.3 | 5.2 |
| 24 h | 166.3 | 8% | 204.5 | 154.4 | 19.5 | 6.2 |
| 30 h | 206.6 | 5% | 259.6 | 192.2 | 23.9 | 7.8 |
| 36 h | 247.2 | 3% | 314.5 | 227.6 | 27.1 | 8.9 |
| 42 h | 287.7 | 3% | 375.0 | 260.7 | 30.5 | 10.1 |
| 48 h | 327.2 | 2% | 435.2 | 292.6 | 31.6 | 10.5 |

**The 25-50 km target is not met** except around +6 h. Gradient boosting and extra features were tried and did not change this materially.
Track error grows with lead time because the inputs describe the storm, not the atmosphere steering it. Getting near 25-50 km at 24-48 h would need
weather-model steering-flow fields (e.g. ERA5/ECMWF winds at 850/500/200 hPa around the storm) and is not a tuning problem.
Landfall weakening is not modelled, so intensity forecasts over land are too strong.

## Limits
Demo only, not an official IMD warning. IMD live feeds are not browser-accessible. Email/SMS alerts are simulated in this version.
Live Open-Meteo/ERA5 responses were tested against mocks only (no internet in the build environment).

## Research: can the error be reduced? (`research/`)
Best-track features only, 5-fold CV grouped by cyclone, mean track error km (Haversine), samples with a previous position:

|   lead_h |   persistence |   climatology |   ridge |   ExtraTrees |   HistGB |   ensemble |
|---------:|--------------:|--------------:|--------:|-------------:|---------:|-----------:|
|        6 |          53.9 |          67.5 |    48.9 |         49.6 |     50.1 |       48.2 |
|       12 |         100.8 |         124   |    84.2 |         85.2 |     86.6 |       82.6 |
|       18 |         149.2 |         174.4 |   119.9 |        122.1 |    124.6 |      118.1 |
|       24 |         198.7 |         218.6 |   158.8 |        159.7 |    161.8 |      154.3 |
|       30 |         252.3 |         270   |   197.5 |        200   |    204.3 |      192.8 |
|       36 |         305.5 |         310.1 |   237.4 |        241.2 |    251.8 |      233.3 |
|       42 |         363.9 |         354.2 |   274.7 |        289   |    295.4 |      274.6 |
|       48 |         422   |         394.7 |   315.5 |        328   |    330.5 |      311.6 |

Random Forest, Extra Trees, gradient boosting, MLP and ridge all land within a few km of each other (`research/model_comparison_cv.csv`); an ensemble gains ~4-5%.
The limit is the information, not the algorithm. ERA5 steering flow is the missing input. ERA5 was not reachable from the build sandbox, so **no ERA5 result exists yet**.
To run it on your machine: `pip install cdsapi xarray netcdf4`, then `python era5_download.py` -> `python era5_features.py` -> `python train_era5.py`
(compare with `python train_era5.py --noera5`). ERA5 is sampled only at the observation time (no future fields). LSTM/Transformer/XGBoost were not run (torch/xgboost not installable here).
Data fix: serials 2011-8 and 2022-14 each contained two storms with identical timestamps; they are now split (`dataset.split_merged`).

## Final evaluation (2022-26 test)
`pip install -r requirements.txt`, then `cd research && python evaluate.py && python report.py`. See `research/REPORT.md` and `research/results_final/`.
This replaces the older statements above that XGBoost/LSTM/Transformer were not run.
