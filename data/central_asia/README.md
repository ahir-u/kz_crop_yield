# Central Asia wheat and grain yield dataset

Region-level wheat and grain yield with matched weather and cropland NDVI.

- **Wheat** (used in the paper): Kazakhstan, Kyrgyzstan, and Uzbekistan, **32 regions, 508 region-years, 2007-2025**.
- **All grain crops**: the same countries and Tajikistan, **35 regions, 526 region-years**.

**Start here:** `wheat_yields.csv` holds the wheat yields and `all_countries.csv` the weather, NDVI, and grain yields. [`run_models.ipynb`](../../notebooks/run_models.ipynb) reruns the models in Colab.

| File | Contents |
|---|---|
| `wheat_yields.csv` | Wheat yield (c/ha) by region and year: Kazakhstan 2004-2025, Kyrgyzstan 2011-2025, Uzbekistan 2010-2024 |
| `all_countries.csv` | Final table for all four countries: grain yield, weather, and NDVI |
| `central_asia_grain_yields.csv` | Grain and wheat yield history for Kyrgyzstan, Tajikistan, and Uzbekistan |
| `kz_yield_weather.csv` | Kazakhstan grain yield and weather, 12 regions, 2005-2025 |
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

- Grain includes legumes in Kazakhstan and Tajikistan. Uzbek yields (wheat and grain) are production divided by sown area.
- Kazakh wheat for merged regions: the area of each part is its wheat harvest divided by its wheat yield, and the merged yield is total harvest divided by total area.
- Do not use `d_yield`, or the same year's production and area, as model inputs: they contain the answer.
- Left out of the final table: Mangystau (no grain data), Atyrau (at most 1,170 ha harvested, unstable yield), and GBAO (weather point in high mountains).
- Kazakh regions created in 2018 or later are merged back into their former regions.

## Sources

- Kazakhstan: Bureau of National Statistics, from the Excel files in `data/` (grain block and its "of them: wheat" block)
- Kyrgyzstan: [data.gov.kg](https://data.gov.kg/dataset/ec05a22d-0d61-47e6-8f97-68b7e032cc69)
- Uzbekistan: National Statistics Committee, CC BY 4.0. Grain: [production](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_275.xlsx), [sown area](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_2038.xlsx). Wheat: [production](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_1458.xlsx), [sown area](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_2761.xlsx)
- Tajikistan: Agency on Statistics, [Regions 2025](https://www.stat.tj/wp-content/uploads/2026/02/regiony-solona-2025.pdf), [Regions 2026](https://www.stat.tj/wp-content/uploads/2026/10/maket-regiony-solona-2026-.pdf)
- Weather: [Open-Meteo](https://open-meteo.com) archive, ERA5, CC BY 4.0
- NDVI: MODIS MOD13Q1 v061, masked with the ESA WorldCover v200 cropland class
- Region borders: FAO GAUL 2015 level 1 (not redistributed here)
