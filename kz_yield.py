"""
Weather, NDVI, harvested area and cereal yield in Kazakhstan's regions.

Install:  pip install pandas numpy scikit-learn matplotlib requests openpyxl xlrd catboost
Step 1:   python3 kz_yield.py --inspect   (shows sheet names and first rows)
Step 2:   set FILES below, then: python3 kz_yield.py
"""
import re
import sys
import time
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------- SETTINGS: edit these ----------------
# (path, sheet). Choose the sheet for cereals and legumes. Regions in rows, years in columns.
FILES = {
    "gross": ("data/gross_harvest.xlsx", "cereals and legumes"),
    "yield": ("data/yield.xlsx", "cereals and legumes"),
    "area":  ("data/harvested_area.xlsx", "Indicator"),
}
NDVI_FILE = "data/kaz-ndvi-subnat-full.csv"
FIRST_YEAR, LAST_YEAR = 2004, 2026
FIRST_TEST_YEAR = 2015
SEASON = [4, 5, 6, 7, 8]          # April-August
OUT = Path("results")

# Approximate point in each region's farming zone (lat, lon), used for weather
COORDS = {
    "Akmola": (52.0, 70.0), "Aktobe": (50.3, 57.5), "Almaty": (44.0, 77.5),
    "Atyrau": (47.5, 52.0), "West Kazakhstan": (51.0, 51.5), "Zhambyl": (43.1, 72.0),
    "Karaganda": (50.0, 72.8), "Kostanay": (52.8, 63.5), "Kyzylorda": (44.8, 65.5),
    "Mangystau": (44.0, 52.5), "Turkistan": (42.5, 69.0), "Pavlodar": (52.5, 76.5),
    "North Kazakhstan": (54.2, 69.0), "East Kazakhstan": (50.3, 81.5),
}

# Regions created or separated later are merged into the old ones, so series stay comparable
PATTERNS = [
    ("Akmola", r"акмол|ақмола|akmol|aqmol|астана|astana|нур-султан|nur-sultan"),
    ("Aktobe", r"актюб|ақтөбе|aktob|aqtob|aktyub"),
    ("Almaty", r"алмат|almat|жетісу|жетысу|zhetis|zhetys|jetis|jetys"),
    ("Atyrau", r"атырау|atyrau"),
    ("West Kazakhstan", r"западно|батыс|batys|west"),
    ("Zhambyl", r"жамбыл|zhambyl|jambyl"),
    ("Karaganda", r"караганд|қарағанд|karagan|qaragan|улытау|ұлытау|ulyt"),
    ("Kostanay", r"костан|қостан|kostan|qostan"),
    ("Kyzylorda", r"кызылорд|қызылорд|kyzylor|qyzylor"),
    ("Mangystau", r"мангист|маңғыст|mangys|mangis"),
    ("Turkistan", r"южно|оңтүстік|ontustik|south|туркест|түркіст|turkist|turkest|шымкент|shymkent"),
    ("Pavlodar", r"павлодар|pavlodar"),
    ("North Kazakhstan", r"северо|солтүстік|soltustik|north"),
    ("East Kazakhstan", r"восточно|шығыс|shygys|shyghys|east|абай|abai|abay"),
]

# Cyrillic letters that look like Latin ones (the tables contain e.g. a Cyrillic "A" in "Aktobe")
LOOKALIKES = str.maketrans("аеорсухкм", "aeopcyxkm")

# Spelling variants of the same administrative unit across the three Excel files
UNIT_ALIASES = {
    "abay": "abai",
    "zhetisu": "zhetisy",
    "southkazakhstanregion": "ontustikkazakhstan",
    "kostanay": "kostanai",
}


def region_name(text):
    t = str(text).lower()
    if re.search("[a-z]", t):
        t = t.translate(LOOKALIKES)
    for name, pattern in PATTERNS:
        if re.search(pattern, t):
            return name
    return None


def unit_key(text):
    """Normalised label used to join the three tables (fixes lookalike letters and spellings)."""
    t = str(text).lower()
    if re.search("[a-z]", t):
        t = t.translate(LOOKALIKES)
    t = re.sub(r"[\W\d_]+", "", t)
    return UNIT_ALIASES.get(t, t)


def inspect():
    for key, (path, _) in FILES.items():
        print(f"\n===== {key}: {path}")
        for name, df in pd.read_excel(path, sheet_name=None, header=None, nrows=10).items():
            print(f"--- sheet: {name!r}\n{df.iloc[:, :8].to_string()}")


def load_table(key):
    path, sheet = FILES[key]
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    def as_year(v):
        m = re.match(r"^\s*((?:19|20)\d{2})(?!\d)", str(v))
        return int(m.group(1)) if m else None

    for i in range(min(30, len(raw))):
        years = {j: as_year(v) for j, v in raw.iloc[i].items() if as_year(v)}
        if len(years) >= 5:
            break
    else:
        raise ValueError(f"{path}: no header row with years found. Run --inspect.")

    rows, seen = [], set()
    for _, r in raw.iloc[i + 1:].iterrows():
        cells = [v.strip() for v in r.iloc[:min(years)] if isinstance(v, str)]
        label = next((v for v in cells if region_name(v)), None)
        if not label:
            continue
        if label in seen:
            break  # a region repeats: the next block of the sheet starts, keep only the first
        region = region_name(label)
        seen.add(label)
        for col, year in years.items():
            value = re.sub(r"\s", "", str(r[col])).replace(",", ".")
            rows.append((region, unit_key(label), year, pd.to_numeric(value, errors="coerce")))
    print(f"{key}: matched rows -> {sorted(seen)}")
    return pd.DataFrame(rows, columns=["region", "unit", "year", key])


def load_stats():
    keys = ["region", "unit", "year"]
    gross, yld, area = (load_table(k) for k in ("gross", "yield", "area"))
    df = gross.merge(yld, on=keys, how="outer").merge(area, on=keys, how="outer")

    have = df.groupby("unit")[["gross", "yield", "area"]].count()
    print("\nUnits missing a whole table (should only be mangystau):")
    print(have[(have == 0).any(axis=1)])

    # Merged regions: sum gross and area, take area-weighted yield
    df["w"] = df["yield"] * df["area"]
    df["wa"] = df["area"].where(df["w"].notna())
    g = df.groupby(["region", "year"])[["gross", "area", "w", "wa"]].sum(min_count=1)
    g["yield"] = g["w"] / g["wa"].replace(0, np.nan)
    g = g[["gross", "area", "yield"]].reset_index()
    return g[g.year.between(FIRST_YEAR, LAST_YEAR)]


def fetch_daily(region, lat, lon):
    """Daily Open-Meteo (ERA5) data for one region, cached so reruns skip the download."""
    end = min(pd.Timestamp.today() - pd.Timedelta(days=7), pd.Timestamp(LAST_YEAR, 12, 31))
    cache = Path("weather_openmeteo") / f"{region}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    print("Downloading weather:", region)
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={"latitude": lat, "longitude": lon,
                "start_date": f"{FIRST_YEAR - 1}-10-01", "end_date": end.strftime("%Y-%m-%d"),
                "daily": "temperature_2m_mean,temperature_2m_max,precipitation_sum,"
                         "relative_humidity_2m_mean",
                "models": "era5", "timezone": "auto"},
        timeout=180)
    if resp.status_code == 429:
        sys.exit(f"Open-Meteo rate limit: {resp.text}\nRun again later; finished regions are saved.")
    resp.raise_for_status()
    d = pd.DataFrame(resp.json()["daily"])
    d.index = pd.to_datetime(d.pop("time"))
    cache.parent.mkdir(exist_ok=True)
    d.to_csv(cache)
    time.sleep(65)  # long requests count as many calls, so stay under the per-minute limit
    return d


def load_weather():
    frames = []
    for region, (lat, lon) in COORDS.items():
        d = fetch_daily(region, lat, lon)
        for year in sorted(set(d.index.year)):
            s = d[(d.index.year == year) & d.index.month.isin(SEASON)]
            w = d[f"{year - 1}-10-01":f"{year}-03-31"]
            if len(s) < 150 or s.isna().any().any():
                continue  # incomplete season
            jj = s[s.index.month.isin([6, 7])]
            frames.append({
                "region": region, "year": year,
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


def load_ndvi():
    d = pd.read_csv(NDVI_FILE, low_memory=False)
    d["date"] = pd.to_datetime(d["date"], errors="coerce", format="mixed")
    for c in ["adm_level", "vim", "viq"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.date.notna()]
    lvl1 = d[d.adm_level == 1]
    lvl2 = d[d.adm_level == 2].assign(PCODE=lambda x: x.PCODE.str[:6])
    d = pd.concat([lvl1, lvl2[~lvl2.PCODE.isin(lvl1.PCODE)]])

    # The file has region codes only, so you map them to names once
    mapfile = Path("pcode_map.csv")
    if not mapfile.exists():
        pd.DataFrame({"PCODE": sorted(d.PCODE.dropna().unique()), "region": ""}).to_csv(mapfile, index=False)
        sys.exit("Created pcode_map.csv. Fill in the region name for each PCODE "
                 "(see HDX 'Kazakhstan - Subnational Administrative Boundaries'), then run again.")
    m = pd.read_csv(mapfile)
    m["region"] = m["region"].map(region_name)
    if m.region.isna().all():
        sys.exit("pcode_map.csv has no recognised region names yet.")
    d = d.merge(m.dropna(), on="PCODE")
    d = d[d.date.dt.month.isin(SEASON)]
    d["year"] = d.date.dt.year
    if "n_pixels" in d:
        d["weight"] = pd.to_numeric(d["n_pixels"], errors="coerce")
    else:
        d["weight"] = 1.0
    # pixel-weighted average across merged regions, per date
    for c in ["vim", "viq"]:
        d[c + "_w"] = d[c] * d.weight
    g = d.groupby(["region", "year", "date"])[["vim_w", "viq_w", "weight"]].sum()
    g = g[["vim_w", "viq_w"]].div(g.weight, axis=0)
    out = g.groupby(["region", "year"]).agg(
        ndvi_mean=("vim_w", "mean"), ndvi_max=("vim_w", "max"),
        ndvi_anomaly=("viq_w", "mean"), n=("vim_w", "size"))
    return out[out.n >= 12].drop(columns="n").reset_index()  # near-complete seasons only


def correlations(df, features):
    # d_yield = year-over-year change, the target the models actually predict
    cols = ["gross", "yield", "d_yield"] + features
    within = df[cols] - df.groupby("region")[cols].transform("mean")
    rows = []
    for target in ["yield", "d_yield", "gross"]:
        for f in features:
            rows.append({"target": target, "feature": f,
                         "pearson": df[f].corr(df[target]),
                         "spearman": df[f].corr(df[target], method="spearman"),
                         "pearson_within_region": within[f].corr(within[target])})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "correlations.csv", index=False)
    print("\nCorrelations\n", res.round(3).to_string(index=False))

    c = within.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Within-region correlations")
    fig.tight_layout()
    fig.savefig(OUT / "correlation_heatmap.png", dpi=200)


def score_by_region(preds, label, models):
    rows = []
    for region, g in preds.groupby("region"):
        base = mean_squared_error(g["yield"], g["persistence"])
        for name in models:
            mse = mean_squared_error(g["yield"], g[name])
            rows.append({
                "feature_set": label, "region": region, "model": name, "n": len(g),
                "mean_yield": g["yield"].mean(),
                "RMSE": mse ** 0.5,
                "RMSE_pct_of_mean": 100 * mse ** 0.5 / g["yield"].mean(),
                "MAE": mean_absolute_error(g["yield"], g[name]),
                "skill_vs_persistence": 1 - mse / base if base > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def evaluate_residual(df, features, label="full"):
    """Predict yield change (y_t - y_{t-1}) with strict expanding window.

    Adds y_{t-1} back before scoring so RMSE/MAE/R2 stay in native yield units.
    Returns (overall scores, per-region scores).
    """
    candidates = {
        "ridge": [
            make_pipeline(StandardScaler(), Ridge(alpha=a))
            for a in np.logspace(0, 4, 21)  # stronger shrinkage for small panels
        ],
        "random_forest": [
            RandomForestRegressor(
                n_estimators=200,
                max_depth=d,
                min_samples_leaf=leaf,
                max_features=0.6,
                random_state=42,
            )
            for d, leaf in product([1, 2, 3], [5, 10, 15])
        ],
        "hgb": [
            HistGradientBoostingRegressor(
                max_depth=d,
                learning_rate=lr,
                max_iter=n,
                min_samples_leaf=leaf,
                l2_regularization=lam,
                random_state=42,
            )
            for d, lr, n, leaf, lam in product(
                [1, 2], [0.02, 0.05], [30, 60, 100], [10, 20], [5.0, 20.0]
            )
        ],
        "catboost": [
            CatBoostRegressor(
                depth=d,
                learning_rate=lr,
                iterations=n,
                l2_leaf_reg=reg,
                random_seed=42,
                verbose=0,
            )
            for d, lr, n, reg in product([2, 3], [0.03, 0.05], [50, 100], [3.0, 10.0])
        ],
    }

    def X_mat(d):
        return d[features].to_numpy(dtype=float)

    def fit_predict_delta(model, train, test):
        y_train_delta = (train["yield"] - train["yield_lag1"]).to_numpy()
        m = clone(model).fit(X_mat(train), y_train_delta)
        return m.predict(X_mat(test)) + test["yield_lag1"].to_numpy()

    def tune(models, train):
        val_years = sorted(train.year.unique())[-4:]

        def err(m):
            return np.mean([
                mean_squared_error(
                    train[train.year == y]["yield"],
                    fit_predict_delta(m, train[train.year < y], train[train.year == y]),
                )
                for y in val_years
            ])

        return min(models, key=err)

    preds = []
    test_years = sorted(y for y in df.year.unique() if y >= FIRST_TEST_YEAR)
    for year in test_years:
        print(f"[{label}] Testing {year}...", flush=True)
        train, test = df[df.year < year], df[df.year == year]
        p = test[["region", "year", "yield"]].copy()
        p["persistence"] = test["yield_lag1"]
        for name, models in candidates.items():
            best = tune(models, train)
            p[name] = fit_predict_delta(best, train, test)
        preds.append(p)

    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(OUT / f"predictions_{label}.csv", index=False)

    model_names = ["persistence", *candidates]
    base_mse = mean_squared_error(preds["yield"], preds["persistence"])
    rows = []
    for name in model_names:
        mse = mean_squared_error(preds["yield"], preds[name])
        rows.append({
            "feature_set": label,
            "model": name,
            "RMSE": mse ** 0.5,
            "MAE": mean_absolute_error(preds["yield"], preds[name]),
            "R2": r2_score(preds["yield"], preds[name]),
            "skill_vs_persistence": 1 - mse / base_mse,
        })

    by_region = score_by_region(preds, label, model_names)
    by_region.to_csv(OUT / f"per_region_{label}.csv", index=False)
    return pd.DataFrame(rows), by_region


def main():
    OUT.mkdir(exist_ok=True)
    stats = load_stats()

    weather, ndvi = load_weather(), load_ndvi()
    print("\nRegions with yield+area:", sorted(stats.dropna(subset=["yield", "area"]).region.unique()))
    print("Regions in weather:", sorted(weather.region.unique()))
    print("Regions in NDVI:", sorted(ndvi.region.unique()))
    df = stats.merge(weather, on=["region", "year"]).merge(ndvi, on=["region", "year"])
    print("After weather+NDVI merge:", df.region.nunique(), "regions,", len(df), "rows")

    # Lags come from the previous calendar year, not just the previous row
    prev = stats[["region", "year", "yield", "area"]].assign(year=lambda x: x.year + 1)
    df = df.merge(prev.rename(columns={"yield": "yield_lag1", "area": "area_lag1"}), on=["region", "year"])
    print("\nMissing values per region before dropna:")
    print(df.isna().groupby(df.region).sum().loc[lambda x: x.sum(axis=1) > 0])
    df = df.replace([np.inf, -np.inf], np.nan).dropna().sort_values(["year", "region"])
    df["d_yield"] = df["yield"] - df["yield_lag1"]
    df.to_csv(OUT / "dataset.csv", index=False)
    print(f"\nDataset: {len(df)} rows, {df.region.nunique()} regions, {df.year.min()}-{df.year.max()}")
    print("Rows per region:", df.groupby("region").size().to_dict())

    climate = ["temp_season", "temp_june_july", "heat_days", "rain_season",
               "rain_june_july", "rain_oct_mar", "humidity_season",
               "humidity_june_july", "ndvi_mean", "ndvi_max", "ndvi_anomaly"]
    correlations(df, climate + ["area", "area_lag1", "yield_lag1"])

    lags_only = ["area_lag1", "yield_lag1"]
    weather_feats = [
        "temp_season", "temp_june_july", "heat_days",
        "rain_season", "rain_june_july", "rain_oct_mar",
        "humidity_season", "humidity_june_july",
    ]
    ndvi_feats = ["ndvi_mean", "ndvi_max", "ndvi_anomaly"]

    sets = {
        "1_lags_only": lags_only,
        "2_lags_weather": lags_only + weather_feats,
        "3_lags_weather_ndvi": lags_only + weather_feats + ndvi_feats,
    }
    results = [evaluate_residual(df, feats, label=name) for name, feats in sets.items()]
    ablation = pd.concat([r[0] for r in results], ignore_index=True)
    per_region = pd.concat([r[1] for r in results], ignore_index=True)

    ablation.to_csv(OUT / "ablation_scores.csv", index=False)
    per_region.to_csv(OUT / "per_region_scores.csv", index=False)
    print("\n3-Stage Ablation (Residual Target: y_t - y_{t-1})\n")
    print(ablation.round(3).to_string(index=False))

    full = per_region[per_region.feature_set == "3_lags_weather_ndvi"]
    skill = full.pivot(index="region", columns="model", values="skill_vs_persistence")
    rmse_pct = full.pivot(index="region", columns="model", values="RMSE_pct_of_mean")
    skill.to_csv(OUT / "per_region_skill_full.csv")
    rmse_pct.to_csv(OUT / "per_region_rmse_pct_full.csv")
    print("\nPer-region skill vs persistence (full feature set)\n")
    print(skill.round(3).to_string())
    print("\nPer-region RMSE as % of mean yield (full feature set)\n")
    print(rmse_pct.round(1).to_string())


if __name__ == "__main__":
    inspect() if "--inspect" in sys.argv else main()
