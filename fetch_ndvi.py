"""Pull April-August MODIS NDVI masked to cropland for all Kazakhstan regions."""

import os
from pathlib import Path

import ee
import pandas as pd

GCP_PROJECT = os.environ.get("GCP_PROJECT_ID", "YOUR_GCP_PROJECT_ID")
FIRST_YEAR, LAST_YEAR = 2004, 2025
OUT_CSV = Path("data/kaz_ndvi_cropland.csv")

NAME_MAP = {
    "Akmolinskaya": "Akmola",
    "Aktyubinskaya": "Aktobe",
    "Almaty": "Almaty",
    "Atyrauskaya": "Atyrau",
    "West Kazakhstan": "West Kazakhstan",
    "Zhambylskaya": "Zhambyl",
    "Karagandinskaya": "Karaganda",
    "Kustanayskaya": "Kostanay",
    "Kzylordinskaya": "Kyzylorda",
    "Mangistauskaya": "Mangystau",
    "South Kazakhstan": "Turkistan",
    "Pavlodarskaya": "Pavlodar",
    "North Kazakhstan": "North Kazakhstan",
    "East Kazakhstan": "East Kazakhstan",
}


def build_ndvi() -> pd.DataFrame:
    ee.Initialize(project=GCP_PROJECT)

    gaul1 = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.eq("ADM0_NAME", "Kazakhstan")
    )
    crop_mask = ee.ImageCollection("ESA/WorldCover/v200").first().eq(40)

    modis = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(f"{FIRST_YEAR}-01-01", f"{LAST_YEAR + 1}-01-01")
        .filter(ee.Filter.calendarRange(4, 8, "month"))
        .select("NDVI")
        .map(
            lambda img: img.multiply(0.0001)
            .updateMask(crop_mask)
            .copyProperties(img, ["system:time_start"])
        )
    )

    clim_mean = modis.filterDate(f"{FIRST_YEAR}-01-01", "2021-01-01").mean()

    rows = []
    for feat in gaul1.getInfo()["features"]:
        adm1 = feat["properties"]["ADM1_NAME"]
        region = NAME_MAP.get(adm1)
        if not region:
            continue
        geom = ee.Feature(feat).geometry()

        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            yr_col = modis.filterDate(f"{year}-04-01", f"{year}-08-31")
            if yr_col.size().getInfo() < 8:
                continue

            yr_mean_img = yr_col.mean()
            yr_max_img = yr_col.max()
            anom_img = yr_mean_img.subtract(clim_mean)

            stats_dict = (
                ee.Image.cat([
                    yr_mean_img.rename("ndvi_mean"),
                    yr_max_img.rename("ndvi_max"),
                    anom_img.rename("ndvi_anomaly"),
                ])
                .reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geom,
                    scale=250,
                    maxPixels=1e8,
                    bestEffort=True,
                )
                .getInfo()
            )
            rows.append({
                "region": region,
                "year": year,
                "ndvi_mean": stats_dict.get("ndvi_mean"),
                "ndvi_max": stats_dict.get("ndvi_max"),
                "ndvi_anomaly": stats_dict.get("ndvi_anomaly"),
            })

    return pd.DataFrame(rows)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = build_ndvi()
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()