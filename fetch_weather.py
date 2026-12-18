"""Download daily Open-Meteo (ERA5) weather and water-balance variables, then build
seasonal features and leakage-free anomalies per region/year.

Output: data/weather_seasonal.csv

The original daily weather cache (data/weather_openmeteo/<region>.csv) is reused as is.
The new variables (reference evapotranspiration, snowfall, soil moisture, vapour pressure
deficit) are cached separately in data/weather_openmeteo/<region>_water.csv.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

FIRST_YEAR, LAST_YEAR = 2004, 2026
SEASON = [4, 5, 6, 7, 8]  # April-August
WEATHER_CACHE_DIR = Path("data/weather_openmeteo")
OUT_CSV = Path("data/weather_seasonal.csv")
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# An anomaly needs this many earlier years of the same region (climatology = mean of earlier years)
ANOMALY_MIN_YEARS = 3

COORDS = {
    "Akmola": (52.0, 70.0),
    "Aktobe": (50.3, 57.5),
    "Almaty": (44.0, 77.5),
    "Atyrau": (47.5, 52.0),
    "West Kazakhstan": (51.0, 51.5),
    "Zhambyl": (43.1, 72.0),
    "Karaganda": (50.0, 72.8),
    "Kostanay": (52.8, 63.5),
    "Kyzylorda": (44.8, 65.5),
    "Mangystau": (44.0, 52.5),
    "Turkistan": (42.5, 69.0),
    "Pavlodar": (52.5, 76.5),
    "North Kazakhstan": (54.2, 69.0),
    "East Kazakhstan": (50.3, 81.5),
}

# ERA5 soil layers: name -> thickness in cm. Root-zone (0-100 cm) moisture is the
# thickness-weighted mean of the three layers.
SOIL_LAYERS = {
    "soil_moisture_0_to_7cm": 7,
    "soil_moisture_7_to_28cm": 21,
    "soil_moisture_28_to_100cm": 72,
}

# Periods follow the forecast dates: data known by 30 Apr (apr), 30 Jun (mayjun), 31 Aug (julaug)
PERIODS = {"apr": [4], "mayjun": [5, 6], "julaug": [7, 8]}

CORE_COLS = [
    "temperature_2m_mean", "temperature_2m_max",
    "precipitation_sum", "relative_humidity_2m_mean",
]


def _end_date() -> pd.Timestamp:
    return min(pd.Timestamp.today() - pd.Timedelta(days=7), pd.Timestamp(LAST_YEAR, 12, 31))


def _get(params: dict) -> dict:
    resp = requests.get(API_URL, params=params, timeout=300)
    if resp.status_code == 429:
        sys.exit(
            f"Open-Meteo rate limit: {resp.text}\n"
            "Run again later; finished regions are already cached."
        )
    resp.raise_for_status()
    return resp.json()


def fetch_daily(region: str, lat: float, lon: float) -> pd.DataFrame:
    """Core daily weather (unchanged from the original script, same cache file)."""
    cache = WEATHER_CACHE_DIR / f"{region}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    print("Downloading weather:", region)
    js = _get({
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{FIRST_YEAR - 1}-10-01",
        "end_date": _end_date().strftime("%Y-%m-%d"),
        "daily": (
            "temperature_2m_mean,temperature_2m_max,precipitation_sum,"
            "relative_humidity_2m_mean"
        ),
        "models": "era5",
        "timezone": "auto",
    })
    d = pd.DataFrame(js["daily"])
    d.index = pd.to_datetime(d.pop("time"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(cache)
    time.sleep(65)
    return d


def fetch_water(region: str, lat: float, lon: float) -> pd.DataFrame:
    """Daily ET0, snowfall, root-zone soil moisture and max vapour pressure deficit.

    Soil moisture and VPD are hourly-only variables, so they are downloaded hourly and
    aggregated to local calendar days here. Only the daily result is cached.
    """
    cache = WEATHER_CACHE_DIR / f"{region}_water.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    print("Downloading water-balance variables:", region)
    js = _get({
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{FIRST_YEAR - 1}-10-01",
        "end_date": _end_date().strftime("%Y-%m-%d"),
        "daily": "et0_fao_evapotranspiration,snowfall_sum",
        "hourly": ",".join(SOIL_LAYERS) + ",vapour_pressure_deficit",
        "models": "era5",
        "timezone": "auto",
    })
    daily = pd.DataFrame(js["daily"])
    daily.index = pd.to_datetime(daily.pop("time"))

    hourly = pd.DataFrame(js["hourly"])
    hourly.index = pd.to_datetime(hourly.pop("time"))
    day = hourly.index.normalize()
    sm_root = sum(hourly[c] * w for c, w in SOIL_LAYERS.items()) / sum(SOIL_LAYERS.values())
    hourly_daily = pd.DataFrame({
        "sm_root": sm_root.groupby(day).mean(),                              # m3/m3
        "vpd_max": hourly["vapour_pressure_deficit"].groupby(day).max(),     # kPa
    })

    out = daily.join(hourly_daily)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache)
    time.sleep(65)
    return out


def _sum(s: pd.Series) -> float:
    """Sum, or NaN when fewer than 90% of the days are present."""
    return s.sum() if s.notna().mean() >= 0.9 else np.nan


def _mean(s: pd.Series) -> float:
    return s.mean() if s.notna().mean() >= 0.9 else np.nan


def water_features(d: pd.DataFrame, year: int) -> dict:
    """Water-balance features. d must contain the column 'wb' (precipitation - ET0, mm/day).

    Known by 30 Apr:  snow_oct_mar, wb_oct_mar, sm_end_mar, wb_apr, sm_apr, vpd_apr
    Known by 30 Jun:  + wb_mayjun, sm_mayjun, vpd_mayjun, wb_to_jun
    Known by 31 Aug:  + wb_julaug, sm_julaug, vpd_julaug, wb_to_aug, aridity_season
    """
    yr = d[d.index.year == year]
    winter = d[f"{year - 1}-10-01":f"{year}-03-31"]

    f = {}
    for name, months in PERIODS.items():
        p = yr[yr.index.month.isin(months)]
        f[f"wb_{name}"] = _sum(p.wb)                  # precipitation - ET0 (mm)
        f[f"sm_{name}"] = _mean(p.sm_root)            # root-zone soil moisture (m3/m3)
        f[f"vpd_{name}"] = _mean(p.vpd_max)           # mean daily max VPD (kPa)
    f["wb_to_jun"] = f["wb_apr"] + f["wb_mayjun"]
    f["wb_to_aug"] = f["wb_to_jun"] + f["wb_julaug"]

    season = yr[yr.index.month.isin(SEASON)]
    pet_season = _sum(season.et0_fao_evapotranspiration)
    rain_season = _sum(season.precipitation_sum)
    f["aridity_season"] = rain_season / pet_season if pet_season > 0 else np.nan  # P / PET

    f["snow_oct_mar"] = _sum(winter.snowfall_sum)     # cm of snowfall
    f["wb_oct_mar"] = _sum(winter.wb)
    f["sm_end_mar"] = _mean(winter.sm_root.loc[f"{year}-03-18":f"{year}-03-31"])
    return f


def build_seasonal_weather() -> pd.DataFrame:
    frames = []
    for region, (lat, lon) in COORDS.items():
        d = fetch_daily(region, lat, lon).join(fetch_water(region, lat, lon))
        d["wb"] = d.precipitation_sum - d.et0_fao_evapotranspiration

        for year in sorted(set(d.index.year)):
            s = d[(d.index.year == year) & d.index.month.isin(SEASON)]
            w = d[f"{year - 1}-10-01":f"{year}-03-31"]
            if len(s) < 150 or s[CORE_COLS].isna().any().any():
                continue  # incomplete season
            jj = s[s.index.month.isin([6, 7])]
            row = {
                "region": region,
                "year": year,
                "temp_season": s.temperature_2m_mean.mean(),
                "temp_june_july": jj.temperature_2m_mean.mean(),
                "heat_days": int((s.temperature_2m_max > 30).sum()),
                "rain_season": s.precipitation_sum.sum(),
                "rain_june_july": jj.precipitation_sum.sum(),
                "rain_oct_mar": w.precipitation_sum.sum(min_count=150),
                "humidity_season": s.relative_humidity_2m_mean.mean(),
                "humidity_june_july": jj.relative_humidity_2m_mean.mean(),
            }
            row.update(water_features(d, year))
            frames.append(row)
    return pd.DataFrame(frames)


def add_anomalies(df: pd.DataFrame, cols: list, min_years: int = ANOMALY_MIN_YEARS,
                  z: bool = False) -> pd.DataFrame:
    """Add <col>_anom = value - mean of the region's EARLIER years (no future data).

    The climatology for year t uses only years before t, so it is safe in an
    expanding-window evaluation. The first `min_years` years of each region stay NaN.
    With z=True, also add <col>_z = anomaly / std of the earlier years.
    """
    df = df.sort_values(["region", "year"]).reset_index(drop=True)
    g = df.groupby("region")
    new = {}
    for c in cols:
        prior = g[c].transform(lambda s: s.shift(1).expanding(min_periods=min_years).mean())
        new[c + "_anom"] = df[c] - prior
        if z:
            sd = g[c].transform(lambda s: s.shift(1).expanding(min_periods=min_years + 1).std())
            new[c + "_z"] = new[c + "_anom"] / sd.replace(0, np.nan)
    return pd.concat([df, pd.DataFrame(new)], axis=1)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = build_seasonal_weather()
    feats = [c for c in df.columns if c not in ("region", "year")]
    df = add_anomalies(df, feats)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows x {df.shape[1]} columns to {OUT_CSV}")
    print("\nMissing values per column (anomalies are NaN in each region's first years):")
    print(df.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
