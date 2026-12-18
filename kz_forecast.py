"""
How early can cereal yield be forecast? Cutoffs: 30 April, 30 June, 31 August.

Put this file next to kz_yield.py, then run:  python3 kz_forecast.py
Results go to results_forecast/ (the main results/ folder is not touched).

For every cutoff three feature variants are scored (set VARIANTS to run fewer):
  base     weather (temperature, rain, snow) + NDVI + past yield/area
  water    base + soil moisture, water balance (rain - potential evaporation), vapour pressure deficit
  anomaly  the 'water' features as anomalies against the region's EARLIER years only
"""
import os
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

import sys

import kz_yield as kz

GCP_PROJECT = os.environ.get("GCP_PROJECT_ID", "kz-crop-yield-ee")
# usage: python3 kz_forecast.py [yield_lag1|mean5] [log]     optional: ONLY=2_june30 python3 ...
BASE = next((a for a in sys.argv[1:] if a in ("yield_lag1", "mean5")), "yield_lag1")
LOG = "log" in sys.argv[1:]
ONLY = os.environ.get("ONLY")
OUT = Path(f"results_forecast_wheat_{BASE}{'_log' if LOG else ''}")

MONTHLY_CSV = Path("data/kaz_monthly.csv")
WATER_CSV = Path("data/kaz_monthly_water.csv")   # new: soil moisture, PET, dew point
YEARS = range(2004, 2026)
NDVI_MONTHS = [4, 5, 6, 7, 8]
WEATHER_MONTHS = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]  # -2, -1, 0 = Oct-Dec of year t-1
SOIL_MONTHS = [3, 4, 5, 6, 7, 8]    # March = spring recharge, known by 30 April
PET_MONTHS = DEW_MONTHS = [4, 5, 6, 7, 8]

# Each variant multiplies the run time. Remove entries to save time.
VARIANTS = ("base", "water", "anomaly")
ANOMALY_MIN_YEARS = 3               # earlier years needed before an anomaly exists
LAGS = ["yield_lag1", "area_lag1"]

# The 12 grain regions used in the paper. Atyrau (tiny sown area) and Mangystau (no grain) are left out.
NAME_MAP = {
    "Akmolinskaya": "Akmola", "Aktyubinskaya": "Aktobe", "Almatinskaya": "Almaty",
    "Jambylslkaya": "Zhambyl", "Karagandinskaya": "Karaganda",
    "Kustanayskaya": "Kostanay", "Kyzylordinskaya": "Kyzylorda",
    "Pavlodarskaya": "Pavlodar", "Severo-kazachstanskaya": "North Kazakhstan",
    "Vostochno-kazachstanskaya": "East Kazakhstan", 
    "Yujno-kazachstanskaya": "Turkistan",
    "Zapadno-kazachstanskaya": "West Kazakhstan",
}


def get_info(obj, retries=6):
    for attempt in range(retries):
        try:
            return obj.getInfo()
        except Exception as err:
            msg = str(err).lower()
            if attempt == retries - 1 or not ("429" in msg or "too many" in msg):
                raise
            time.sleep(6 * (attempt + 1))


def month_start(year, m):
    return ee.Date.fromYMD(year, 1, 1).advance(m - 1, "month")


def fetch_monthly():
    """One row per region and year, one column per month and variable. Resumable."""
    ee.Initialize(project=GCP_PROJECT)
    MONTHLY_CSV.parent.mkdir(exist_ok=True)
    done = set()
    if MONTHLY_CSV.exists():
        old = pd.read_csv(MONTHLY_CSV)
        done = set(zip(old.region, old.year))

    regions = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.eq("ADM0_NAME", "Kazakhstan"))
    crop = ee.ImageCollection("ESA/WorldCover/v200").first().eq(40)
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
    # A 16-day composite is dated by its LAST day, so no data after the cutoff leaks in
    modis = ee.ImageCollection("MODIS/061/MOD13Q1").select("NDVI").map(
        lambda i: i.multiply(0.0001).updateMask(crop).set(
            "end", i.date().advance(15, "day").millis()))

    for feat in get_info(regions)["features"]:
        region = NAME_MAP.get(feat["properties"]["ADM1_NAME"])
        if not region:
            continue
        geom = ee.Feature(feat).geometry()
        for year in YEARS:
            if (region, year) in done:
                continue
            weather, ndvi = [], []
            for m in WEATHER_MONTHS:
                start = month_start(year, m)
                img = ee.Image(era.filterDate(start, start.advance(1, "month")).first())
                weather.append(img.select(
                    ["temperature_2m", "total_precipitation_sum", "snow_depth_water_equivalent"],
                    [f"temp_{m}", f"rain_{m}", f"snow_{m}"]))
            for m in NDVI_MONTHS:
                start = month_start(year, m)
                col = modis.filter(ee.Filter.gte("end", start.millis())).filter(
                    ee.Filter.lt("end", start.advance(1, "month").millis()))
                ndvi.append(col.mean().rename(f"ndvi_{m}"))

            row = {"region": region, "year": year}
            for images, scale in ((weather, 11000), (ndvi, 1000)):
                row.update(get_info(ee.Image.cat(images).reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=geom,
                    scale=scale, maxPixels=1e9, bestEffort=True)))
            pd.DataFrame([row]).reindex(columns=columns()).to_csv(
                MONTHLY_CSV, mode="a", header=not MONTHLY_CSV.exists(), index=False)
            print(f"Saved {region} {year}", flush=True)


def columns():
    weather = [f"{v}_{m}" for v in ("temp", "rain", "snow") for m in WEATHER_MONTHS]
    return ["region", "year", *weather, *[f"ndvi_{m}" for m in NDVI_MONTHS]]


def water_columns():
    return ["region", "year",
            *[f"sm_{m}" for m in SOIL_MONTHS],
            *[f"pet_{m}" for m in PET_MONTHS],
            *[f"dew_{m}" for m in DEW_MONTHS]]


def fetch_monthly_water():
    """Monthly root-zone soil moisture, potential evaporation and dew point (ERA5-Land).

    Kept in its own CSV so the weather/NDVI rows already downloaded stay valid. Resumable.
    """
    ee.Initialize(project=GCP_PROJECT)
    WATER_CSV.parent.mkdir(exist_ok=True)
    done = set()
    if WATER_CSV.exists():
        old = pd.read_csv(WATER_CSV)
        done = set(zip(old.region, old.year))

    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
    needed = ["volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
              "volumetric_soil_water_layer_3", "potential_evaporation_sum",
              "dewpoint_temperature_2m"]
    have = get_info(era.first().bandNames())
    missing = [b for b in needed if b not in have]
    if missing:
        close = [b for b in have if "evap" in b or "soil_water" in b or "dewpoint" in b]
        raise SystemExit(f"ERA5-Land bands not found: {missing}\nSimilar bands: {close}")

    regions = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.eq("ADM0_NAME", "Kazakhstan"))

    def month_img(year, m):
        start = month_start(year, m)
        return ee.Image(era.filterDate(start, start.advance(1, "month")).first())

    for feat in get_info(regions)["features"]:
        region = NAME_MAP.get(feat["properties"]["ADM1_NAME"])
        if not region:
            continue
        geom = ee.Feature(feat).geometry()
        for year in YEARS:
            if (region, year) in done:
                continue
            images = []
            for m in SOIL_MONTHS:
                img = month_img(year, m)
                # root zone (0-100 cm): layers weighted by thickness (7, 21 and 72 cm)
                sm = (img.select("volumetric_soil_water_layer_1").multiply(0.07)
                      .add(img.select("volumetric_soil_water_layer_2").multiply(0.21))
                      .add(img.select("volumetric_soil_water_layer_3").multiply(0.72)))
                images.append(sm.rename(f"sm_{m}"))
            for m in PET_MONTHS:
                images.append(month_img(year, m).select("potential_evaporation_sum")
                              .rename(f"pet_{m}"))
            for m in DEW_MONTHS:
                images.append(month_img(year, m).select("dewpoint_temperature_2m")
                              .rename(f"dew_{m}"))

            row = {"region": region, "year": year}
            row.update(get_info(ee.Image.cat(images).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=geom,
                scale=11000, maxPixels=1e9, bestEffort=True)))
            pd.DataFrame([row]).reindex(columns=water_columns()).to_csv(
                WATER_CSV, mode="a", header=not WATER_CSV.exists(), index=False)
            print(f"Saved water {region} {year}", flush=True)


def add_anomalies(d, cols, min_years=ANOMALY_MIN_YEARS):
    """<col>_anom = value minus the mean of the SAME region's earlier years (no future data).

    The climatology for year t only uses years before t, so it is safe in an
    expanding-window evaluation. The first `min_years` years of each region stay NaN.
    """
    d = d.sort_values(["region", "year"]).reset_index(drop=True)
    g = d.groupby("region")
    new = {c + "_anom": d[c] - g[c].transform(
        lambda s: s.shift(1).expanding(min_periods=min_years).mean()) for c in cols}
    return pd.concat([d, pd.DataFrame(new)], axis=1)


def build_features(monthly, water):
    monthly = monthly.merge(water, on=["region", "year"], how="left")
    d = monthly[["region", "year"]].copy()

    def temp(months):
        return monthly[[f"temp_{m}" for m in months]].mean(axis=1, skipna=False) - 273.15

    def rain(months):
        return monthly[[f"rain_{m}" for m in months]].sum(axis=1, min_count=len(months)) * 1000

    def pet(months):
        # ERA5-Land stores evaporation as a negative flux; abs() makes the sign convention irrelevant
        total = monthly[[f"pet_{m}" for m in months]].sum(axis=1, min_count=len(months))
        return total.abs() * 1000      # m -> mm

    def sm(months):
        return monthly[[f"sm_{m}" for m in months]].mean(axis=1, skipna=False)

    def vpd(months):
        """Vapour pressure deficit (kPa) from monthly mean temperature and dew point."""
        def es(c):
            return 0.6108 * np.exp(17.27 * c / (c + 237.3))
        t = monthly[[f"temp_{m}" for m in months]].to_numpy() - 273.15
        td = monthly[[f"dew_{m}" for m in months]].to_numpy() - 273.15
        return pd.Series((es(t) - es(td)).mean(axis=1), index=monthly.index)

    def ndvi(months, how):
        block = monthly[[f"ndvi_{m}" for m in months]]
        return getattr(block, how)(axis=1, skipna=False)

    winter = [-2, -1, 0, 1, 2, 3]
    d["temp_oct_mar"], d["rain_oct_mar"] = temp(winter), rain(winter)
    d["snow_jan_mar"] = monthly[["snow_1", "snow_2", "snow_3"]].mean(axis=1) * 1000
    d["temp_apr"], d["rain_apr"] = temp([4]), rain([4])
    d["temp_may_jun"], d["rain_may_jun"] = temp([5, 6]), rain([5, 6])
    d["temp_jul_aug"], d["rain_jul_aug"] = temp([7, 8]), rain([7, 8])
    for label, months in (("jun", [4, 5, 6]), ("aug", NDVI_MONTHS)):
        d[f"ndvi_mean_{label}"] = ndvi(months, "mean")
        d[f"ndvi_max_{label}"] = ndvi(months, "max")

    # Water balance (rain - potential evaporation, mm), root-zone soil moisture (m3/m3), VPD (kPa)
    d["sm_mar"], d["sm_apr"] = sm([3]), sm([4])
    d["wb_apr"] = rain([4]) - pet([4])
    d["vpd_apr"] = vpd([4])
    d["sm_may_jun"] = sm([5, 6])
    d["wb_may_jun"] = rain([5, 6]) - pet([5, 6])
    d["vpd_may_jun"] = vpd([5, 6])
    d["wb_to_jun"] = d["wb_apr"] + d["wb_may_jun"]
    d["sm_jul_aug"] = sm([7, 8])
    d["wb_jul_aug"] = rain([7, 8]) - pet([7, 8])
    d["vpd_jul_aug"] = vpd([7, 8])
    d["wb_to_aug"] = d["wb_to_jun"] + d["wb_jul_aug"]

    # Anomalies against earlier years of the same region. Done on the full 2004+ table,
    # before any rows are dropped, so the climatology uses every available earlier year.
    d = add_anomalies(d, [c for c in d.columns if c not in ("region", "year")])

    # Previous season's NDVI
    prev = d[["region", "year", "ndvi_mean_aug", "ndvi_max_aug"]].assign(year=lambda x: x.year + 1)
    prev.columns = ["region", "year", "ndvi_mean_prev", "ndvi_max_prev"]
    return d.merge(prev, on=["region", "year"])


def anomaly_version(feats):
    """Swap each weather/NDVI/water feature for its anomaly; keep past yield, area and prev NDVI."""
    return [f if f in LAGS or f.endswith("_prev") else f + "_anom" for f in feats]


def report(labels, main_model="ridge"):
    """Per-region errors and accuracy for every cutoff and model, from the saved predictions."""
    rows = []
    for label in labels:
        preds = pd.read_csv(OUT / f"predictions_{label}.csv")
        models = [c for c in preds.columns if c not in ("region", "year", "yield")]
        groups = [("ALL REGIONS", preds), *preds.groupby("region")]
        for region, g in groups:
            for m in models:
                err = (g[m] - g["yield"]).abs()
                rmse = ((g[m] - g["yield"]) ** 2).mean() ** 0.5
                rows.append({
                    "cutoff": label, "region": region, "model": m, "n": len(g),
                    "RMSE": rmse, "MAE": err.mean(),
                    "RMSE_pct": 100 * rmse / g["yield"].mean(),
                    # 100 minus total absolute error as a share of total yield
                    "accuracy_pct": 100 * (1 - err.sum() / g["yield"].sum()),
                    "within_20pct": 100 * (err <= 0.2 * g["yield"]).mean(),
                })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "accuracy_report.csv", index=False)

    for label in labels:
        part = res[(res.cutoff == label) & res.model.isin(["persistence", main_model])]
        table = part.pivot(index="region", columns="model",
                           values=["RMSE", "MAE", "accuracy_pct", "within_20pct"])
        print(f"\n===== {label}: {main_model} vs persistence =====")
        print(table.round(1).to_string())

    print("\nOverall accuracy, all models\n")
    overall = res[res.region == "ALL REGIONS"].drop(columns=["region", "n"])
    print(overall.round(2).to_string(index=False))


def main():
    OUT.mkdir(exist_ok=True)
    kz.OUT = OUT  # reuse the same models and expanding-window evaluation
    print(f"Target block: {kz.BLOCK} | base: {BASE} | log: {LOG} | output: {OUT}")
    stats = kz.load_stats()
    fetch_monthly()
    fetch_monthly_water()
    feats = build_features(pd.read_csv(MONTHLY_CSV), pd.read_csv(WATER_CSV))

    april = ["yield_lag1", "area_lag1", "ndvi_mean_prev", "ndvi_max_prev",
             "temp_oct_mar", "rain_oct_mar", "snow_jan_mar", "temp_apr", "rain_apr"]
    june = april + ["temp_may_jun", "rain_may_jun", "ndvi_mean_jun", "ndvi_max_jun"]
    august = [f for f in june if not f.endswith("_jun") or f.startswith(("temp", "rain"))]
    august += ["temp_jul_aug", "rain_jul_aug", "ndvi_mean_aug", "ndvi_max_aug"]

    water_apr = ["sm_mar", "sm_apr", "wb_apr"]
    water_jun = ["sm_may_jun", "wb_to_jun", "vpd_may_jun"]
    water_aug = ["sm_jul_aug", "wb_to_aug", "vpd_jul_aug"]
    cutoffs = {
        "1_april30": (april, water_apr),
        "2_june30": (june, water_apr + water_jun),
        "3_august31": (august, water_apr + water_jun + water_aug),
    }
    sets = {}
    for name, (base, water) in cutoffs.items():
        if "base" in VARIANTS:
            sets[name] = base
        if "water" in VARIANTS:
            sets[name + "_water"] = base + water
        if "anomaly" in VARIANTS:
            sets[name + "_anom"] = anomaly_version(base + water)
    if ONLY:
        sets = {k: v for k, v in sets.items() if k.startswith(ONLY)}

    # History from the shared helper: yield_lag1, area_lag1, mean5 (also scored as a baseline)
    df = kz.add_history(stats[["region", "year", "yield"]], stats)
    # One shared table, so all forecast dates and variants are scored on identical rows
    df = df.merge(feats, on=["region", "year"]).replace([np.inf, -np.inf], np.nan)
    needed = sorted({c for f in sets.values() for c in f}
                    | {"yield", "yield_lag1", "area_lag1", "mean5"})
    print("\nMissing values in the columns used (before dropping rows):")
    print(df[needed].isna().sum()[lambda s: s > 0].to_string() or "none")
    df = df.dropna(subset=needed).sort_values(["year", "region"])
    df.to_csv(OUT / "dataset.csv", index=False)
    print(f"Dataset: {len(df)} rows, {df.region.nunique()} regions, {df.year.min()}-{df.year.max()}")
    print("2025 yield by region (check against the wheat block):")
    print(df[df.year == df.year.max()].set_index("region")["yield"].round(1).to_string())

    results = [kz.evaluate_residual(df, f, label=name, base=BASE, log=LOG)
               for name, f in sets.items()]
    overall = pd.concat([r[0] for r in results], ignore_index=True)
    overall.to_csv(OUT / "forecast_scores.csv", index=False)
    pd.concat([r[1] for r in results]).to_csv(OUT / "per_region_scores.csv", index=False)
    print("\nForecast skill by cutoff date\n")
    print(overall.round(3).to_string(index=False))
    report(list(sets))


if __name__ == "__main__":
    main()
