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
    years_list = ee.List.sequence(FIRST_YEAR, LAST_YEAR)

    features = gaul1.getInfo()["features"]
    rows = []

    for feat in features:
        adm1 = feat["properties"]["ADM1_NAME"]
        region = NAME_MAP.get(adm1)
        if not region:
            continue

        print(f"Fetching {region} ({FIRST_YEAR}-{LAST_YEAR})...", flush=True)
        geom = ee.Feature(feat).geometry()

        def per_year(yr):
            yr = ee.Number(yr)
            start = ee.Date.fromYMD(yr, 4, 1)
            end = ee.Date.fromYMD(yr, 8, 31)
            yr_col = modis.filterDate(start, end)
            count = yr_col.size()

            yr_mean_img = yr_col.mean()
            yr_max_img = yr_col.max()
            anom_img = yr_mean_img.subtract(clim_mean)

            stats = (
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
            )

            return ee.Feature(
                None,
                {
                    "region": region,
                    "year": yr,
                    "count": count,
                    "ndvi_mean": stats.get("ndvi_mean"),
                    "ndvi_max": stats.get("ndvi_max"),
                    "ndvi_anomaly": stats.get("ndvi_anomaly"),
                },
            )

        fc_result = ee.FeatureCollection(years_list.map(per_year)).getInfo()
        for item in fc_result["features"]:
            props = item["properties"]
            if (props.get("count") or 0) >= 8:
                rows.append({
                    "region": props["region"],
                    "year": int(props["year"]),
                    "ndvi_mean": props.get("ndvi_mean"),
                    "ndvi_max": props.get("ndvi_max"),
                    "ndvi_anomaly": props.get("ndvi_anomaly"),
                })

    return pd.DataFrame(rows)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = build_ndvi()
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
