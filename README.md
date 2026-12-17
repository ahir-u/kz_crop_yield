# Kazakhstan Regional Crop Yield Forecasting (`kz_yield`)

Code and experiments for forecasting regional crop yield in Kazakhstan using official agricultural statistics, Open-Meteo ERA5 weather/humidity features, and subnational MODIS NDVI data. Built as a working research script for the **2027 IEEE 4th International Student Conference on Digital Generation** (Astana, Kazakhstan).

---

## Overview

Instead of predicting raw yield ($y_t$) directly across regions with very different baseline levels, the modeling pipeline predicts **year-over-year yield change** ($\Delta y_t = y_t - y_{t-1}$) using a strict expanding time-window evaluation and adds $y_{t-1}$ back to compute metrics in native yield units:

- **Baselines & Linear Model:** Persistence ($y_{t-1}$) and regularized `Ridge` regression (with feature scaling inside training folds).
- **Tree & Boosting Models:** `RandomForestRegressor`, `HistGradientBoostingRegressor`, and `CatBoostRegressor` with shallow depth and regularization to limit overfitting on a compact panel.
- **3-Stage Feature Ablation:**
  1. `1_lags_only`: Lagged yield and lagged harvested area (`yield_lag1`, `area_lag1`).
  2. `2_lags_weather`: Adds April–August and prior-winter (`Oct–Mar`) weather/humidity summaries (temperature, heat days $> 30\,^\circ\text{C}$, precipitation, and relative humidity).
  3. `3_lags_weather_ndvi`: Adds growing-season NDVI summary metrics (`ndvi_mean`, `ndvi_max`, `ndvi_anomaly`).

---

## Project Structure

```text
kz_yield/
├── kz_yield.py            # Data loading, weather fetch/cache, NDVI aggregation, correlations, and ablation
├── pcode_map.csv          # PCODE-to-region mapping for subnational NDVI data
├── data/                  # Local Excel spreadsheets and NDVI CSV (not committed if large/private)
├── weather_openmeteo/     # Cached daily Open-Meteo ERA5 CSVs per region
└── results/               # Generated CSVs and plots (correlations, predictions, ablation scores)
```
