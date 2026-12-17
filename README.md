# Kazakhstan Regional Crop Yield Forecasting (`kz_yield`)

Code and experiments for forecasting regional crop yield in Kazakhstan using official agricultural statistics, Open-Meteo ERA5 weather/humidity features, and subnational MODIS NDVI data. Built as a working research script for the 2027 IEEE 4th International Student Conference on Digital Generation (Astana, Kazakhstan).

## Overview

Regions differ a lot in baseline yield, so instead of predicting raw yield ($y_t$) directly, the pipeline predicts the **year-over-year change** ($\Delta y_t = y_t - y_{t-1}$). It uses a strict expanding-window evaluation (train on all years before the test year, then test on that year). $y_{t-1}$ is added back so all metrics are reported in native yield units.

**Models**
- **Baselines / linear:** Persistence ($\hat{y}_t = y_{t-1}$) and Ridge regression (scaling fitted inside training folds only).
- **Tree / boosting:** RandomForest, HistGradientBoosting, and CatBoost, with shallow depth and regularization to limit overfitting on a small panel.

**3-stage feature ablation**

| Stage | Features |
|---|---|
| `1_lags_only` | `yield_lag1`, `area_lag1` |
| `2_lags_weather` | Stage 1 + April–August and prior-winter (Oct–Mar) temperature, heat days (> 30 °C), precipitation, relative humidity |
| `3_lags_weather_ndvi` | Stage 2 + growing-season NDVI summaries (`ndvi_mean`, `ndvi_max`, `ndvi_anomaly`) |

## Data

- Official regional yield, gross harvest, and sown area spreadsheets (2005–2025)
- Open-Meteo ERA5 daily weather at one representative coordinate per region
- Subnational MODIS NDVI (regions mapped via `pcode_map.csv`)
- Final modeling panel: **127 region-year rows, 7 regions, 2005–2025**
- Evaluation years: 2015–2025 (expanding window)

## Project Structure

```
kz_yield/
├── kz_yield.py            # Data loading, weather fetch/cache, NDVI aggregation, correlations, ablation
├── pcode_map.csv          # PCODE-to-region mapping for subnational NDVI data
├── data/                  # Local Excel spreadsheets and NDVI CSV (not committed if large/private)
├── weather_openmeteo/     # Cached daily Open-Meteo ERA5 CSVs per region
└── results/               # Generated CSVs and plots (correlations, predictions, ablation scores)
```
