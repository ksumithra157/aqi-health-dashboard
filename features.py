import numpy as np
import pandas as pd

RAW_DATA_PATH = "data/air_quality.csv"

POLLUTANT_COLS = [
    "pm2_5_mean", "pm2_5_max",
    "pm10_mean", "pm10_max",
    "no2_mean", "so2_mean",
    "o3_8h_max", "co_8h_max",
    "dust_mean", "aod_mean",
    "india_aqi", "india_aqi_pm",
]

BASE_FEATURE_COLS = POLLUTANT_COLS + [
    "city_code",
    "pm_ratio",
    "month", "day_of_week", "is_weekend", "sin_doy", "cos_doy",
    "india_aqi_lag_1", "india_aqi_lag_2", "india_aqi_lag_3", "india_aqi_lag_7", "india_aqi_lag_14",
    "pm2_5_mean_lag_1", "pm2_5_mean_lag_3", "pm2_5_mean_lag_7",
    "india_aqi_roll_3", "india_aqi_roll_7", "india_aqi_roll_14", "india_aqi_roll_7_std",
    "pm2_5_mean_roll_3", "pm2_5_mean_roll_7",
    "aqi_diff_1", "aqi_diff_7",
]

TARGET_CALENDAR_COLS = [
    "target_month", "target_dow", "target_is_weekend", "target_sin_doy", "target_cos_doy",
]

ALL_FEATURE_COLS = BASE_FEATURE_COLS + TARGET_CALENDAR_COLS


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Summer"
    elif month in (6, 7, 8, 9):
        return "Monsoon"
    else:
        return "Post-Monsoon"


def load_and_clean(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["city"] = df["city"].astype(str).str.strip()
    df = df.sort_values(["city", "date"]).drop_duplicates(subset=["city", "date"]).reset_index(drop=True)

    # Interpolate small gaps strictly inside each city (never across cities)
    present_cols = [c for c in POLLUTANT_COLS if c in df.columns]
    g = df.groupby("city", group_keys=False)
    for col in present_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = g[col].transform(lambda s: s.interpolate(method="linear", limit=7, limit_direction="both"))
        df[col] = g[col].transform(lambda s: s.ffill().bfill())

    if "dominant_pollutant" in df.columns:
        df["dominant_pollutant"] = df["dominant_pollutant"].fillna("Unknown")

    df = df.dropna(subset=["india_aqi", "pm2_5_mean"]).reset_index(drop=True)
    df["season"] = df["date"].dt.month.map(get_season)
    return df


def add_features(df: pd.DataFrame, city_to_code: dict) -> pd.DataFrame:
    df = df.sort_values(["city", "date"]).copy().reset_index(drop=True)

    df["city_code"] = df["city"].map(city_to_code).fillna(-1).astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    doy = df["date"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    df["pm_ratio"] = df["pm2_5_mean"] / (df["pm10_mean"].clip(lower=0) + 1e-5)

    g = df.groupby("city", group_keys=False)

    # Lag features (past days relative to day t)
    for lag in (1, 2, 3, 7, 14):
        df[f"india_aqi_lag_{lag}"] = g["india_aqi"].shift(lag)
    for lag in (1, 3, 7):
        df[f"pm2_5_mean_lag_{lag}"] = g["pm2_5_mean"].shift(lag)

    # Rolling statistics up to and including day t (used to predict t+1 .. t+7)
    for win in (3, 7, 14):
        df[f"india_aqi_roll_{win}"] = g["india_aqi"].transform(lambda s: s.rolling(win, min_periods=1).mean())
    df["india_aqi_roll_7_std"] = g["india_aqi"].transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)

    for win in (3, 7):
        df[f"pm2_5_mean_roll_{win}"] = g["pm2_5_mean"].transform(lambda s: s.rolling(win, min_periods=1).mean())

    df["aqi_diff_1"] = df["india_aqi"] - df["india_aqi_lag_1"]
    df["aqi_diff_7"] = df["india_aqi"] - df["india_aqi_lag_7"]

    return df


def add_target_calendar_features(df_X: pd.DataFrame, base_dates: pd.Series, horizon: int) -> pd.DataFrame:
    out = df_X.copy()
    t_dates = pd.to_datetime(base_dates) + pd.Timedelta(days=horizon)
    out["target_month"] = t_dates.dt.month.values
    out["target_dow"] = t_dates.dt.dayofweek.values
    out["target_is_weekend"] = (t_dates.dt.dayofweek >= 5).astype(int).values
    t_doy = t_dates.dt.dayofyear.values
    out["target_sin_doy"] = np.sin(2 * np.pi * t_doy / 365.25)
    out["target_cos_doy"] = np.cos(2 * np.pi * t_doy / 365.25)
    return out[ALL_FEATURE_COLS]