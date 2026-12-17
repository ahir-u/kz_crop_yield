"""Download daily Open-Meteo (ERA5) weather and build seasonal features per region/year."""

import sys
import time
from pathlib import Path

import pandas as pd
import requests

FIRST_YEAR, LAST_YEAR = 2004, 2026
SEASON = [4, 5, 6, 7, 8]  # April-August
WEATHER_CACHE_DIR = Path("data/weather_openmeteo")
OUT_CSV = Path("data/weather_seasonal.csv")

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


def fetch_daily(region: str, lat: float, lon: float) -> pd.DataFrame:
    end = min(pd.Timestamp.today() - pd.Timedelta(days=7), pd.Timestamp(LAST_YEAR, 12, 31))
    cache = WEATHER_CACHE_DIR / f"{region}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    print("Downloading weather:", region)
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": f"{FIRST_YEAR - 1}-10-01",
            "end_date": end.strftime("%Y-%m-%d"),
            "daily": (
                "temperature_2m_mean,temperature_2m_max,precipitation_sum,"
                "relative_humidity_2m_mean"
            ),
            "models": "era5",
            "timezone": "auto",
        },
        timeout=180,
    )
    if resp.status_code == 429:
        sys.exit(
            f"Open-Meteo rate limit: {resp.text}\n"
            "Run again later; finished regions are already cached."
        )
    resp.raise_for_status()

    d = pd.DataFrame(resp.json()["daily"])
    d.index = pd.to_datetime(d.pop("time"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(cache)
    time.sleep(65)
    return d


def build_seasonal_weather() -> pd.DataFrame:
    frames = []
    for region, (lat, lon) in COORDS.items():
        d = fetch_daily(region, lat, lon)
        for year in sorted(set(d.index.year)):
            s = d[(d.index.year == year) & d.index.month.isin(SEASON)]
            w = d[f"{year - 1}-10-01":f"{year}-03-31"]
            if len(s) < 150 or s.isna().any().any():
                continue
            jj = s[s.index.month.isin([6, 7])]
            frames.append({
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
            })
    return pd.DataFrame(frames)


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = build_seasonal_weather()
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()