# Central Asia grain yield dataset

Region-level grain yield with matched weather and cropland NDVI for Kazakhstan, Kyrgyzstan, Tajikistan, and Uzbekistan: **35 regions, 526 region-years, 2007-2025**.

**Start here:** `all_countries.csv` is the final table. [`run_models.ipynb`](../../notebooks/run_models.ipynb) reruns the models in Colab.

| File | Contents |
|---|---|
| `all_countries.csv` | Final table for all four countries |
| `central_asia_grain_yields.csv` | Yield history for Kyrgyzstan, Tajikistan, and Uzbekistan |
| `kz_yield_weather.csv` | Kazakhstan yield and weather, 12 regions, 2005-2025 |
| `ca_dataset.csv` | Kyrgyzstan, Tajikistan, and Uzbekistan before GBAO is removed |
| `ca_ndvi_cropland.csv` | April-August cropland NDVI, 2004-2025, without Kazakhstan |
| `../kaz_ndvi_cropland.csv` | April-August cropland NDVI for Kazakhstan |
| `ndvi_june.csv` | Mean and maximum cropland NDVI from 1 April to 20 June, 2004-2025, all four countries, for the 30 June forecast |
| `ca_weather_seasonal.csv`, `weather_openmeteo/` | Seasonal and daily weather |
| `ca_points.csv` | Weather point used for each region |
| [`notebooks/central_asia_dataset.ipynb`](../../notebooks/central_asia_dataset.ipynb) | Notebook that collects NDVI and weather |
| [`notebooks/run_models.ipynb`](../../notebooks/run_models.ipynb) | Notebook that builds the features and tests the models |

## Columns of `all_countries.csv`

| Column | Meaning |
|---|---|
| `yield` | Yield of all grain crops, centners per hectare (divide by 10 for t/ha) |
| `yield_lag1`, `d_yield` | Yield of the previous year; change from the previous year |
| `temp_season`, `humidity_season` | Mean temperature (°C) and relative humidity (%), April-August |
| `temp_june_july`, `humidity_june_july` | The same for June-July |
| `rain_season`, `rain_june_july`, `rain_oct_mar` | Precipitation (mm), April-August, June-July, previous October-March |
| `heat_days` | Days above 30 °C, April-August |
| `ndvi_mean`, `ndvi_max` | Mean and maximum NDVI on cropland, April-August, 250 m |
| `ndvi_anomaly` | `ndvi_mean` minus the mean of all earlier years since 2004 |

## Notes

- Grain includes legumes in Kazakhstan and Tajikistan. Uzbek yield is production divided by sown area.
- Do not use `d_yield`, or the same year's production and area, as model inputs: they contain the answer.
- Left out of the final table: Mangystau (no grain data), Atyrau (at most 1,170 ha harvested, unstable yield), and GBAO (weather point in high mountains).
- Kazakh regions created in 2018 or later are merged back into their former regions.

## Sources

- Kazakhstan: Bureau of National Statistics, from the Excel files in `data/`
- Kyrgyzstan: [data.gov.kg](https://data.gov.kg/dataset/ec05a22d-0d61-47e6-8f97-68b7e032cc69)
- Uzbekistan: National Statistics Committee, CC BY 4.0, [production](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_275.xlsx), [sown area](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_2038.xlsx)
- Tajikistan: Agency on Statistics, [Regions 2025](https://www.stat.tj/wp-content/uploads/2026/02/regiony-solona-2025.pdf), [Regions 2026](https://www.stat.tj/wp-content/uploads/2026/10/maket-regiony-solona-2026-.pdf)
- Weather: [Open-Meteo](https://open-meteo.com) archive, ERA5, CC BY 4.0
- NDVI: MODIS MOD13Q1 v061, masked with the ESA WorldCover v200 cropland class
- Region borders: FAO GAUL 2015 level 1 (not redistributed here)
