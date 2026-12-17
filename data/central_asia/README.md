# Central Asia data

Region-level grain yield, weather, and cropland NDVI for Kyrgyzstan, Tajikistan, and Uzbekistan, in the same format as the Kazakhstan data.

| File | Contents |
|---|---|
| `ca_dataset.csv` | Final table: 304 rows, 24 regions |
| `ca_ndvi_cropland.csv` | April-August NDVI on cropland, 2004-2025 |
| `ca_weather_seasonal.csv` | Seasonal weather features, 2004-2025 |
| `weather_openmeteo/` | Daily Open-Meteo (ERA5) weather, one file per region |
| `ca_points.csv` | Weather point used for each region |
| `kz_yield_weather.csv` | Kazakhstan yield and weather, 12 regions, 2005-2025, no NDVI |
| `central_asia_dataset.ipynb` | Colab notebook that builds the tables |

Yield (`yield`) is all grain in centners per hectare. For Uzbekistan it is production divided by sown area, so `gross_kt` and `area_ha` must not be used as model inputs.

The GBAO weather point lies high in the mountains (April-August mean 0.6-4.5 °C), so this region should be excluded from modeling.

## Sources

- Kyrgyzstan: [data.gov.kg](https://data.gov.kg/dataset/ec05a22d-0d61-47e6-8f97-68b7e032cc69)
- Uzbekistan: National Statistics Committee, CC BY 4.0, [production](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_275.xlsx), [sown area](https://api.siat.stat.uz/media/uploads/sdmx/sdmx_data_2038.xlsx)
- Tajikistan: Agency on Statistics, [Regions 2025](https://www.stat.tj/wp-content/uploads/2026/02/regiony-solona-2025.pdf), [Regions 2026](https://www.stat.tj/wp-content/uploads/2026/10/maket-regiony-solona-2026-.pdf)
- Kazakhstan: Bureau of National Statistics, from the Excel files in `data/`
- NDVI: MODIS MOD13Q1 v061, masked with the ESA WorldCover v200 cropland class
- Region borders: FAO GAUL 2015 level 1
- Weather: Open-Meteo archive, ERA5
