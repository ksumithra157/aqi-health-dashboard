import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    ALL_FEATURE_COLS,
    BASE_FEATURE_COLS,
    add_features,
    add_target_calendar_features,
    get_season,
    load_and_clean,
)

try:
    from xgboost import XGBRegressor
    HAS_XGB = False
except ImportError:
    HAS_XGB = False


def make_main_model():
    if HAS_XGB:
        return XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=7,
        learning_rate=0.06,
        random_state=42,
    )


def compute_metrics(y_true, y_pred, current_val=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    mask = y_true >= 10.0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else 0.0

    out = {"RMSE": round(rmse, 2), "MAE": round(mae, 2), "MAPE_%": round(mape, 2), "R2": round(r2, 4)}
    if current_val is not None:
        cv = np.asarray(current_val, dtype=float)
        dir_acc = float(np.mean(np.sign(y_pred - cv) == np.sign(y_true - cv)) * 100)
        out["Direction_Acc_%"] = round(dir_acc, 2)
    return out


def main():
    os.makedirs("models", exist_ok=True)
    engine_name = "XGBoost" if HAS_XGB else "HistGradientBoosting (sklearn)"
    print(f"Main model engine: {engine_name}")

    print("Loading and cleaning dataset...")
    df = load_and_clean()
    cities = sorted(df["city"].unique().tolist())
    city_to_code = {c: i for i, c in enumerate(cities)}
    print(f"Loaded {len(df):,} rows across {len(cities)} cities ({df['date'].min().date()} to {df['date'].max().date()})")

    df = add_features(df, city_to_code)

    # Strictly chronological 80/20 date split (NO random split!)
    unique_dates = np.sort(df["date"].unique())
    split_idx = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[split_idx])
    print(f"Time-based split cutoff: train < {cutoff_date.date()} | test >= {cutoff_date.date()}")

    metrics = {
        "engine": engine_name,
        "split_date": str(cutoff_date.date()),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "num_rows": int(len(df)),
        "num_cities": int(len(cities)),
        "day1_comparison": {},
        "seasonal_day1": {},
        "horizon_aqi": {},
        "horizon_pm25": {},
    }

    # --- Part A: Day-1 Model Comparison ---
    print("\n--- Evaluating Day-1 (next-day AQI) models ---")
    df_h1 = df.copy()
    df_h1["target"] = df_h1.groupby("city")["india_aqi"].shift(-1)
    df_h1 = df_h1.dropna(subset=["target", "india_aqi_lag_14"]).reset_index(drop=True)
    X_all = add_target_calendar_features(df_h1[BASE_FEATURE_COLS], df_h1["date"], horizon=1)
    y_all = df_h1["target"].values

    train_mask = df_h1["date"] < cutoff_date
    test_mask = ~train_mask
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    cur_test = df_h1.loc[test_mask, "india_aqi"].values

    # 1. Baseline (Last value)
    m_base = compute_metrics(y_test, cur_test, cur_test)
    metrics["day1_comparison"]["Baseline (Last Value)"] = m_base
    print("Baseline:", m_base)

    # 2. Ridge Regression
    ridge = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])
    ridge.fit(X_train, y_train)
    m_ridge = compute_metrics(y_test, ridge.predict(X_test), cur_test)
    metrics["day1_comparison"]["Ridge Regression"] = m_ridge
    print("Ridge:   ", m_ridge)

    # 3. Random Forest
    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=80, max_depth=14, n_jobs=-1, random_state=42)),
    ])
    rf.fit(X_train, y_train)
    m_rf = compute_metrics(y_test, rf.predict(X_test), cur_test)
    metrics["day1_comparison"]["Random Forest"] = m_rf
    print("RF:      ", m_rf)

    # 4. Main model (XGBoost or HistGBR)
    main_h1 = make_main_model()
    main_h1.fit(X_train, y_train)
    pred_h1 = main_h1.predict(X_test)
    m_main = compute_metrics(y_test, pred_h1, cur_test)
    metrics["day1_comparison"][engine_name] = m_main
    print(f"{engine_name}:", m_main)

    # Seasonal evaluation on test set (using target date's season)
    target_seasons = (df_h1.loc[test_mask, "date"] + pd.Timedelta(days=1)).dt.month.map(get_season).values
    for s in ["Winter", "Summer", "Monsoon", "Post-Monsoon"]:
        sm = target_seasons == s
        if sm.sum() > 0:
            metrics["seasonal_day1"][s] = compute_metrics(y_test[sm], pred_h1[sm], cur_test[sm])

    # --- Part B: Train 1-7 Day Direct Models (AQI + PM2.5) ---
    aqi_models = {}
    pm25_models = {}

    print("\n--- Training 1-7 day forecast models ---")
    for h in range(1, 8):
        print(f"Training horizon +{h} day(s)...")
        tmp = df.copy()
        tmp["t_aqi"] = tmp.groupby("city")["india_aqi"].shift(-h)
        tmp["t_pm25"] = tmp.groupby("city")["pm2_5_mean"].shift(-h)
        tmp = tmp.dropna(subset=["t_aqi", "t_pm25", "india_aqi_lag_14"]).reset_index(drop=True)

        Xh = add_target_calendar_features(tmp[BASE_FEATURE_COLS], tmp["date"], horizon=h)
        tr = tmp["date"] < cutoff_date
        te = ~tr

        # AQI model
        if h == 1:
            m_aqi = main_h1
        else:
            m_aqi = make_main_model()
            m_aqi.fit(Xh[tr], tmp.loc[tr, "t_aqi"].values)
        p_aqi = m_aqi.predict(Xh[te])
        metrics["horizon_aqi"][f"Day +{h}"] = compute_metrics(
            tmp.loc[te, "t_aqi"].values, p_aqi, tmp.loc[te, "india_aqi"].values
        )
        aqi_models[h] = m_aqi

        # PM2.5 model
        m_pm = make_main_model()
        m_pm.fit(Xh[tr], tmp.loc[tr, "t_pm25"].values)
        p_pm = m_pm.predict(Xh[te])
        metrics["horizon_pm25"][f"Day +{h}"] = compute_metrics(
            tmp.loc[te, "t_pm25"].values, p_pm, tmp.loc[te, "pm2_5_mean"].values
        )
        pm25_models[h] = m_pm

    artifacts = {
        "engine": engine_name,
        "cities": cities,
        "city_to_code": city_to_code,
        "feature_cols": ALL_FEATURE_COLS,
        "aqi_models": aqi_models,
        "pm25_models": pm25_models,
    }
    joblib.dump(artifacts, "models/artifacts.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved models/artifacts.joblib and models/metrics.json!")
    print("Day-1 AQI R2:", metrics["day1_comparison"][engine_name]["R2"],
          "| MAE:", metrics["day1_comparison"][engine_name]["MAE"],
          "| Direction Acc:", metrics["day1_comparison"][engine_name]["Direction_Acc_%"], "%")


if __name__ == "__main__":
    main()