"""
Weather, NDVI, harvested area and cereal yield in Kazakhstan's regions.

Install:  pip install pandas numpy scikit-learn matplotlib requests openpyxl xlrd catboost
Step 1:   python3 kz_yield.py --inspect   (shows sheet names and first rows)
Step 2:   python3 fetch_weather.py and python3 fetch_ndvi.py (once), then: python3 kz_yield.py

Feature stages (ablation):
  1_lags_only          past yield, past area, gap between 5-year mean yield and last year's yield
  2_lags_weather       + raw seasonal weather
  3_lags_weather_ndvi  + NDVI
  4_plus_water         + soil moisture / water balance / VPD (from fetch_weather.py)
  5_anomalies          lags + anomalies of weather and water features + NDVI

Baselines: persistence (y_{t-1}) and the mean of the previous five years (mean_5yr).
"""
import re
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ---------------- SETTINGS: edit these ----------------
# (path, sheet). Choose the sheet for cereals and legumes. Regions in rows, years in columns.
FILES = {
    "gross": ("data/gross_harvest.xlsx", "cereals and legumes"),
    "yield": ("data/yield.xlsx", "cereals and legumes"),
    "area":  ("data/harvested_area.xlsx", "Indicator"),
}
WEATHER_FILE = Path("data/weather_seasonal.csv")
NDVI_FILE = Path("data/kaz_ndvi_cropland.csv")
FIRST_YEAR, LAST_YEAR = 2004, 2026
FIRST_TEST_YEAR = 2015
SEASON = [4, 5, 6, 7, 8]          # April-August
OUT = Path("results_wheat")
BLOCK = "wheat"          # "wheat" or "total"
WHEAT_MARK = re.compile(r"wheat|пшениц|бидай", re.I)

# Extra candidate models (extra trees, elastic net, SVR) and a mean-of-models ensemble.
# Set to False for a faster run.
EXTRA_MODELS = True


# Regions created or separated later are merged into the old ones, so series stay comparable
PATTERNS = [
    ("Akmola", r"акмол|ақмола|akmol|aqmol|астана|astana|нур-султан|nur-sultan"),
    ("Aktobe", r"актюб|ақтөбе|aktob|aqtob|aktyub"),
    ("Almaty", r"алмат|almat|жетісу|жетысу|zhetis|zhetys|jetis|jetys"),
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

    # Tables have an "in total" block, then an "of them: wheat" block with the same region labels
    body = raw.iloc[i + 1:]
    mark = next((k for k, row in body.iterrows()
                 if any(isinstance(v, str) and WHEAT_MARK.search(v) for v in row)), None)
    if mark is None:
        print(f"WARNING {key}: no wheat marker row found, reading the whole sheet")
    elif BLOCK == "wheat":
        body = body.loc[mark + 1:]
    else:
        body = body.loc[:mark - 1]

    rows, seen = [], set()
    for _, r in body.iterrows():
        cells = [v.strip() for v in r.iloc[:min(years)] if isinstance(v, str)]
        label = next((v for v in cells if region_name(v)), None)
        if not label:
            continue
        if label in seen:
            break  # a region repeats: the next block starts, keep only the first
        region = region_name(label)
        seen.add(label)
        for col, year in years.items():
            value = re.sub(r"\s", "", str(r[col])).replace(",", ".")
            rows.append((region, unit_key(label), year, pd.to_numeric(value, errors="coerce")))
    print(f"{key} [{BLOCK}]: matched rows -> {sorted(seen)}")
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


def load_weather() -> pd.DataFrame:
    if not WEATHER_FILE.exists():
        raise FileNotFoundError(f"{WEATHER_FILE} not found. Run `python3 fetch_weather.py` first.")
    return pd.read_csv(WEATHER_FILE)


def load_ndvi() -> pd.DataFrame:
    if not NDVI_FILE.exists():
        raise FileNotFoundError(f"{NDVI_FILE} not found. Run `python3 fetch_ndvi.py` first.")
    d = pd.read_csv(NDVI_FILE)
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    for c in ["ndvi_mean", "ndvi_max", "ndvi_anomaly"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["region", "year", "ndvi_mean", "ndvi_max", "ndvi_anomaly"])


def add_history(df, stats):
    """Add yield_lag1, area_lag1, mean5 (mean yield of the previous 5 years) and yield_gap5.

    Lags come from the previous calendar year, not just the previous row. mean5 needs at least
    3 earlier years (min_periods=3), so it is available earlier than a strict 5-year window.
    """
    prev = stats[["region", "year", "yield", "area"]].assign(year=lambda x: x.year + 1)
    df = df.merge(prev.rename(columns={"yield": "yield_lag1", "area": "area_lag1"}),
                  on=["region", "year"])
    s = stats.sort_values(["region", "year"]).copy()
    s["mean5"] = s.groupby("region")["yield"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=3).mean())
    df = df.merge(s[["region", "year", "mean5"]], on=["region", "year"], how="left")
    df["yield_gap5"] = df["mean5"] - df["yield_lag1"]
    return df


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
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=5)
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


def evaluate_residual(df, features, label="full", base="yield_lag1", log=False):
    """Predict yield change (y_t - y_{t-1}) with strict expanding window.

    Adds y_{t-1} back before scoring so RMSE/MAE/R2 stay in native yield units.
    Returns (overall scores, per-region scores). If df has a 'mean5' column, the
    five-year-mean baseline is scored too.
    """
    if log:
        assert (df["yield"] > 0).all() and (df[base] > 0).all(), "log target needs positive yields"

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
    if EXTRA_MODELS:
        candidates["extra_trees"] = [
            ExtraTreesRegressor(n_estimators=300, max_depth=d, min_samples_leaf=leaf,
                                max_features=0.6, random_state=42)
            for d, leaf in product([2, 3, 4], [5, 10])
        ]
        candidates["elastic_net"] = [
            make_pipeline(StandardScaler(), ElasticNet(alpha=a, l1_ratio=l1, max_iter=20000))
            for a, l1 in product(np.logspace(-2, 1, 8), [0.2, 0.5, 0.8])
        ]
        candidates["svr"] = [
            make_pipeline(StandardScaler(), SVR(C=c, epsilon=eps, gamma="scale"))
            for c, eps in product([0.3, 1, 3], [0.1, 0.5])
        ]
    ensemble_members = ["random_forest", "hgb", "catboost"]

    def X_mat(d):
        return d[features].to_numpy(dtype=float)

    def fit_predict_delta(model, train, test):
        b_tr, b_te = train[base].to_numpy(), test[base].to_numpy()
        y = train["yield"].to_numpy()
        target = np.log(y / b_tr) if log else y - b_tr
        m = clone(model).fit(X_mat(train), target)
        p = m.predict(X_mat(test))
        return b_te * np.exp(p) if log else b_te + p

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

    has_mean5 = "mean5" in df.columns
    preds = []
    test_years = sorted(y for y in df.year.unique() if y >= FIRST_TEST_YEAR)
    for year in test_years:
        print(f"[{label}] Testing {year}...", flush=True)
        train, test = df[df.year < year], df[df.year == year]
        p = test[["region", "year", "yield"]].copy()
        p["persistence"] = test["yield_lag1"]
        if has_mean5:
            p["mean_5yr"] = test["mean5"]
        for name, models in candidates.items():
            best = tune(models, train)
            p[name] = fit_predict_delta(best, train, test)
        p["ensemble"] = p[ensemble_members].mean(axis=1)
        preds.append(p)

    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(OUT / f"predictions_{label}.csv", index=False)

    model_names = ["persistence", *(["mean_5yr"] if has_mean5 else []), *candidates, "ensemble"]
    base_mse = mean_squared_error(preds["yield"], preds["persistence"])
    mean5_mse = mean_squared_error(preds["yield"], preds["mean_5yr"]) if has_mean5 else None
    rows = []
    for name in model_names:
        mse = mean_squared_error(preds["yield"], preds[name])
        row = {
            "feature_set": label,
            "model": name,
            "RMSE": mse ** 0.5,
            "MAE": mean_absolute_error(preds["yield"], preds[name]),
            "R2": r2_score(preds["yield"], preds[name]),
            "skill_vs_persistence": 1 - mse / base_mse,
        }
        if has_mean5:
            row["skill_vs_mean5yr"] = 1 - mse / mean5_mse
        rows.append(row)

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

    df = add_history(df, stats)

    # ---- feature stages ----
    lags_only = ["area_lag1", "yield_lag1", "yield_gap5"]
    weather_feats = [
        "temp_season", "temp_june_july", "heat_days",
        "rain_season", "rain_june_july", "rain_oct_mar",
        "humidity_season", "humidity_june_july",
    ]
    ndvi_feats = ["ndvi_mean", "ndvi_max", "ndvi_anomaly"]
    # water features come from fetch_weather.py (soil moisture, water balance, VPD)
    water_feats = ["sm_end_mar", "snow_oct_mar", "wb_to_jun",
                   "sm_mayjun", "vpd_julaug", "wb_to_aug"]
    anom_feats = [f + "_anom" for f in weather_feats + water_feats]

    sets = {
        "1_lags_only": lags_only,
        "2_lags_weather": lags_only + weather_feats,
        "3_lags_weather_ndvi": lags_only + weather_feats + ndvi_feats,
        "4_plus_water": lags_only + weather_feats + water_feats + ndvi_feats,
        "5_anomalies": lags_only + anom_feats + ndvi_feats,
    }

    # Only the columns actually used decide which rows are dropped, so every stage is
    # scored on identical rows.
    needed = sorted({c for fs in sets.values() for c in fs}
                    | {"yield", "yield_lag1", "area_lag1", "mean5"})
    df = df.replace([np.inf, -np.inf], np.nan)
    print("\nMissing values per region in the columns used (before dropping rows):")
    print(df[needed].isna().groupby(df.region).sum().loc[lambda x: x.sum(axis=1) > 0])
    df = df.dropna(subset=needed).sort_values(["year", "region"])
    df["d_yield"] = df["yield"] - df["yield_lag1"]
    df.to_csv(OUT / "dataset.csv", index=False)
    print(f"\nDataset: {len(df)} rows, {df.region.nunique()} regions, {df.year.min()}-{df.year.max()}")
    print("Rows per region:", df.groupby("region").size().to_dict())

    climate = ["temp_season", "temp_june_july", "heat_days", "rain_season",
               "rain_june_july", "rain_oct_mar", "humidity_season",
               "humidity_june_july", "ndvi_mean", "ndvi_max", "ndvi_anomaly"]
    correlations(df, climate + water_feats + ["area", "area_lag1", "yield_lag1", "yield_gap5"])

    results = [evaluate_residual(df, feats, label=name) for name, feats in sets.items()]
    ablation = pd.concat([r[0] for r in results], ignore_index=True)
    per_region = pd.concat([r[1] for r in results], ignore_index=True)

    ablation.to_csv(OUT / "ablation_scores.csv", index=False)
    per_region.to_csv(OUT / "per_region_scores.csv", index=False)
    print("\nAblation (residual target: y_t - y_{t-1})\n")
    print(ablation.round(3).to_string(index=False))

    full = per_region[per_region.feature_set == "4_plus_water"]
    skill = full.pivot(index="region", columns="model", values="skill_vs_persistence")
    rmse_pct = full.pivot(index="region", columns="model", values="RMSE_pct_of_mean")
    skill.to_csv(OUT / "per_region_skill_full.csv")
    rmse_pct.to_csv(OUT / "per_region_rmse_pct_full.csv")
    print("\nPer-region skill vs persistence (stage 4_plus_water)\n")
    print(skill.round(3).to_string())
    print("\nPer-region RMSE as % of mean yield (stage 4_plus_water)\n")
    print(rmse_pct.round(1).to_string())


if __name__ == "__main__":
    inspect() if "--inspect" in sys.argv else main()
