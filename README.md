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

## Setup & Usage

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib requests openpyxl xlrd catboost
```

Inspect Excel sheets (optional):

```bash
python3 kz_yield.py --inspect
```

Run the full pipeline:

```bash
python3 kz_yield.py
```

Weather downloads are cached in `weather_openmeteo/` with a pause between requests to respect rate limits, so later runs reuse cached data.

## Results

Residual target ($y_t - y_{t-1}$), expanding-window evaluation, 2015–2025. Skill is the MSE reduction relative to persistence:
$\text{skill} = 1 - \text{MSE}_{\text{model}} / \text{MSE}_{\text{persistence}}$.

| Feature set | Model | RMSE | MAE | R² | Skill vs. persistence |
|---|---|---|---|---|---|
| 1_lags_only | persistence | 4.506 | 3.557 | 0.881 | 0.000 |
| 1_lags_only | ridge | 4.666 | 3.662 | 0.872 | -0.072 |
| 1_lags_only | random_forest | 4.540 | 3.619 | 0.879 | -0.015 |
| 1_lags_only | hgb | 4.675 | 3.799 | 0.871 | -0.076 |
| 1_lags_only | catboost | 4.517 | 3.617 | 0.880 | -0.005 |
| 2_lags_weather | ridge | 4.649 | 3.725 | 0.873 | -0.064 |
| 2_lags_weather | random_forest | 4.298 | 3.429 | 0.891 | 0.090 |
| 2_lags_weather | hgb | 4.321 | 3.514 | 0.890 | 0.080 |
| 2_lags_weather | catboost | 4.219 | 3.362 | 0.895 | 0.123 |
| 3_lags_weather_ndvi | ridge | 4.571 | 3.668 | 0.877 | -0.029 |
| 3_lags_weather_ndvi | random_forest | 4.206 | 3.428 | 0.896 | 0.129 |
| 3_lags_weather_ndvi | hgb | 4.280 | 3.435 | 0.892 | 0.098 |
| 3_lags_weather_ndvi | **catboost** | **4.169** | **3.340** | **0.898** | **0.144** |

Persistence is identical across stages (it uses no features), so it is listed once.

**Key observations**
- Lagged yield and area alone do not beat persistence.
- Adding weather gives the largest improvement, and NDVI adds a smaller further gain.
- Ridge never beats persistence, which suggests the weather–yield relationship is nonlinear.
- CatBoost with all features is best (about 14% lower MSE than persistence).

## Notes & Limitations

- **Small panel:** Regional annual data gives few samples, so gains over persistence are modest. Treat results as a comparative benchmark, not an operational forecast.
- **Statistical uncertainty:** Differences between top models (e.g., CatBoost vs. RandomForest) are small and have not been tested for significance.
- **Administrative approximations:** Newer or split administrative units are merged into legacy equivalents for series continuity.
- **Spatial approximation:** Weather is sampled at a single representative coordinate per region.
- **In-season features:** April–August weather and NDVI reflect in-season conditions, not pre-planting forecasts.
- **R² inflation:** R² is computed on native yield levels, so it is high even for persistence. Skill vs. persistence is the more informative metric.

## Conference

2027 IEEE 4th International Student Conference on Digital Generation, Astana, Kazakhstan.
