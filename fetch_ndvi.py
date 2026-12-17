import os
import time
from pathlib import Path

import ee
import pandas as pd
from googleapiclient.errors import HttpError

GCP_PROJECT = os.environ.get("GCP_PROJECT_ID", "YOUR_GCP_PROJECT_ID")
FIRST_YEAR, LAST_YEAR = 2004, 2025
OUT_CSV = Path("data/kaz_ndvi_cropland.csv")
COLUMNS = ["region", "year", "ndvi_mean", "ndvi_max", "ndvi_anomaly"]

NAME_MAP = {
    "Akmolinskaya": "Akmola",
    "Aktyubinskaya": "Aktobe",
    "Almatinskaya": "Almaty",
    "Atyrauskaya": "Atyrau",
    "Jambylslkaya": "Zhambyl",
    "Karagandinskaya": "Karaganda",
    "Kustanayskaya": "Kostanay",
    "Kzylordinskaya": "Kyzylorda",
    "Mangistauskaya": "Mangystau",
    "Pavlodarskaya": "Pavlodar",
    "Severo-kazachstanskaya": "North Kazakhstan",
    "Vostochno-kazachstanskaya": "East Kazakhstan",
    "Yujno-kazachstanskaya": "Turkistan",
    "Zapadno-kazachstanskaya": "West Kazakhstan",
}


def get_info_with_retry(obj, max_retries: int = 6):
    for attempt in range(max_retries):
        try:
            return obj.getInfo()
        except (HttpError, ee.EEException) as err:
            msg = str(err).lower()
            limited = "too many" in msg or "429" in msg
            if not limited or attempt == max_retries - 1:
                raise
            wait = 6 * (attempt + 1)
            print(f"  Rate limited, retrying in {wait}s...", flush=True)
            time.sleep(wait)


def append_region_rows(rows: list[dict], out_csv: Path) -> None:
    if not rows:
        return
    df_new = pd.DataFrame(rows, columns=COLUMNS)
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    df_new.to_csv(
        out_csv,
        mode="a",
        header=not file_exists,
        index=False,
    )


def build_ndvi() -> pd.DataFrame:
    ee.Initialize(project=GCP_PROJECT)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    done_regions: set[str] = set()
    if OUT_CSV.exists() and OUT_CSV.stat().st_size > 0:
        existing_df = pd.read_csv(OUT_CSV)
        if "region" in existing_df.columns:
            done_regions = set(existing_df["region"].dropna().unique())
            print(f"Resuming: {len(done_regions)} region(s) already saved -> {sorted(done_regions)}", flush=True)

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
    features = get_info_with_retry(gaul1)["features"]

    for feat in features:
        adm1 = feat["properties"]["ADM1_NAME"]
        region = NAME_MAP.get(adm1)
        if not region:
            continue

        if region in done_regions:
            print(f"Skipping {region} (already in {OUT_CSV})", flush=True)
            continue

        print(f"Fetching {region} ({FIRST_YEAR}-{LAST_YEAR})...", flush=True)
        geom = ee.Feature(feat).geometry()
        region_rows = []

        for chunk_start in range(FIRST_YEAR, LAST_YEAR + 1, 5):
            chunk_end = min(chunk_start + 4, LAST_YEAR)
            years_chunk = ee.List.sequence(chunk_start, chunk_end)

            def per_year(yr):
                yr = ee.Number(yr)
                start = ee.Date.fromYMD(yr, 4, 1)
                end = ee.Date.fromYMD(yr, 8, 31)
                yr_col = modis.filterDate(start, end)
                count = yr_col.size()

                yr_mean_img = yr_col.mean()
                yr_max_img = yr_col.max()
                anom_img = yr_mean_img.subtract(clim_mean)

                stats = ee.Image.cat([
                    yr_mean_img.rename("ndvi_mean"),
                    yr_max_img.rename("ndvi_max"),
                    anom_img.rename("ndvi_anomaly"),
                ]).reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=geom,
                    scale=1000,
                    maxPixels=1e8,
                    bestEffort=True,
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

            fc_result = get_info_with_retry(ee.FeatureCollection(years_chunk.map(per_year)))
            for item in fc_result["features"]:
                props = item["properties"]
                if (props.get("count") or 0) >= 8:
                    region_rows.append({
                        "region": props["region"],
                        "year": int(props["year"]),
                        "ndvi_mean": props.get("ndvi_mean"),
                        "ndvi_max": props.get("ndvi_max"),
                        "ndvi_anomaly": props.get("ndvi_anomaly"),
                    })

            time.sleep(1.5)

        # Immediately append this region to disk
        append_region_rows(region_rows, OUT_CSV)
        done_regions.add(region)
        print(f"  Saved {len(region_rows)} rows for {region} immediately to {OUT_CSV}", flush=True)

    return pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame(columns=COLUMNS)


def main() -> None:
    df = build_ndvi()
    print(f"Done. Total rows in {OUT_CSV}: {len(df)}")


if __name__ == "__main__":
    main()
