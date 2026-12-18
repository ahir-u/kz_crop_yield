# Central Asia Regional Wheat Yield Benchmark

Open dataset and code for forecasting region-level wheat yield in Kazakhstan, Kyrgyzstan, and Uzbekistan from weather and satellite vegetation data. Prepared for the 2027 IEEE 4th International Student Conference on Digital Generation (Astana, Kazakhstan).

**Main question:** how early in the season can the change in wheat yield from the previous year be predicted? Forecasts are made with the data known on 30 April, 30 June, and 31 August.

## Dataset

**Wheat: 32 regions, 508 region-years, up to 2025.** Wheat yields are in [`data/central_asia/wheat_yields.csv`](data/central_asia/wheat_yields.csv); weather and NDVI for each region and year are in [`data/central_asia/all_countries.csv`](data/central_asia/all_countries.csv). Columns and sources are described in [`data/central_asia/README.md`](data/central_asia/README.md).

| Country    | Regions | Years     | Rows | Wheat yield, t/ha (SD) |
| ---------- | ------- | --------- | ---- | ---------------------- |
| Kazakhstan | 12      | 2007-2025 | 228  | 1.22 (0.44)            |
| Kyrgyzstan | 7       | 2012-2025 | 98   | 2.19 (0.40)            |
| Uzbekistan | 13      | 2011-2024 | 182  | 4.84 (1.21)            |

- **Yield:** official regional statistics of each country. Yields of all grain crops are also included, for these countries and Tajikistan (526 region-years).
- **Weather:** ERA5 reanalysis through Open-Meteo, one point per region.
- **Vegetation:** MODIS MOD13Q1 NDVI at 250 m, cropland pixels only (ESA WorldCover 2021).

Turkmenistan is not included: no regional statistics were found. For Tajikistan, regional data were found only for all grain crops and only from 2019, so it is in the dataset but not modeled.

## Method

- **Target:** the change in yield from the previous year; the forecast adds it back to last year's yield.
- **Test:** expanding window. Each year is predicted by models trained only on earlier years (Kazakhstan 2015-2025, Kyrgyzstan 2018-2025, Uzbekistan 2018-2024).
- **Models:** ridge regression, random forest, and CatBoost.
- **Baselines:** last year's yield (persistence) and the mean of the previous five years.
- **Score:** skill relative to persistence, 100 × (1 − (RMSE / RMSE of persistence)²), with 95% intervals from resampling whole test years.
- **Bad years** (yield at most 80% of the five-year mean), Kazakhstan only: precision, recall, F1, and PR-AUC.

## How to run

Open [`notebooks/run_models.ipynb`](notebooks/run_models.ipynb) in Google Colab and choose **Runtime > Run all**. It downloads this repository, builds the features, runs all models, and saves `predictions.csv`, `summary.csv`, `bad_year_summary.csv`, and `ci_summary.csv`. No Earth Engine account is needed.

`CROP = "wheat"` in the first code cell gives the results in the paper; `CROP = "grain"` repeats them for all grain crops.

To collect NDVI and weather again from scratch, use [`notebooks/central_asia_dataset.ipynb`](notebooks/central_asia_dataset.ipynb) (needs a Google Earth Engine project).

## Repository structure

```
kz_crop_yield/
├── notebooks/
│   ├── run_models.ipynb            # features, models, results (used in the paper)
│   └── central_asia_dataset.ipynb  # collects NDVI and weather for KG, TJ, UZ
├── data/
│   ├── central_asia/               # final dataset (wheat and grain) + README
│   ├── yield.xlsx, gross_harvest.xlsx, harvested_area.xlsx   # Kazakhstan statistics
│   ├── kaz_ndvi_cropland.csv       # Kazakhstan cropland NDVI
│   ├── weather_openmeteo/          # Kazakhstan daily weather
│   └── weather_seasonal.csv
├── kz_yield.py                     # Kazakhstan statistics loader and region merge
├── fetch_ndvi.py, fetch_weather.py # Kazakhstan NDVI and weather download scripts
└── requirements.txt
```

The paper's results come from `notebooks/run_models.ipynb`.

## License

Data and code: [CC BY 4.0](LICENSE). The source statistics remain under the terms of the national statistical offices; see [`data/central_asia/README.md`](data/central_asia/README.md).
