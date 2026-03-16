import json
import joblib
import numpy as np
import pandas as pd

from src.config import settings


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_latest_snapshot(
    df: pd.DataFrame,
    group_col: str = "product_type_name",
    date_col: str = "week",
) -> pd.DataFrame:
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])

    latest_idx = (
        data.sort_values([group_col, date_col])
        .groupby(group_col)[date_col]
        .idxmax()
    )

    snapshot = data.loc[latest_idx].copy()
    snapshot = snapshot.sort_values(group_col).reset_index(drop=True)

    return snapshot


def prepare_inference_matrix(
    snapshot_df: pd.DataFrame,
    feature_cols,
    categorical_cols=None,
) -> pd.DataFrame:
    data = snapshot_df.copy()
    categorical_cols = categorical_cols or []

    missing_cols = [col for col in feature_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required inference columns: {missing_cols}")

    X = data[feature_cols].copy()

    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].astype("category")

    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    X[numeric_cols] = X[numeric_cols].fillna(0)

    return X


def run_inference(modeling_table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    data = modeling_table.copy()
    data["week"] = pd.to_datetime(data["week"])

    snapshot = build_latest_snapshot(
        data,
        group_col="product_type_name",
        date_col="week",
    )

    forecast_week = snapshot["week"].max() + pd.Timedelta(days=7)

    # Demand model (champion = V2/V3 log model file path)
    demand_model = joblib.load(settings.DEMAND_LOG_MODEL_PATH)
    demand_feature_cols = load_json(settings.DEMAND_LOG_FEATURE_COLUMNS_PATH)
    demand_metadata = load_json(settings.DEMAND_LOG_METADATA_PATH)
    demand_categorical_cols = demand_metadata.get("categorical_cols", [])

    X_demand = prepare_inference_matrix(
        snapshot_df=snapshot,
        feature_cols=demand_feature_cols,
        categorical_cols=demand_categorical_cols,
    )

    predicted_log_sales = demand_model.predict(X_demand)
    predicted_sales = np.expm1(predicted_log_sales).clip(min=0)

    # Trend model
    trend_model = joblib.load(settings.TREND_MODEL_PATH)
    trend_feature_cols = load_json(settings.TREND_FEATURE_COLUMNS_PATH)
    trend_metadata = load_json(settings.TREND_METADATA_PATH)
    trend_categorical_cols = trend_metadata.get("categorical_cols", [])

    X_trend = prepare_inference_matrix(
        snapshot_df=snapshot,
        feature_cols=trend_feature_cols,
        categorical_cols=trend_categorical_cols,
    )

    predicted_trend = trend_model.predict(X_trend)

    result = snapshot[
        [
            "product_type_name",
            "week",
            "sales",
            "sales_lag_1",
            "sales_ma_4",
            "avg_price",
            "avg_buyer_age",
        ]
    ].copy()

    result = result.rename(
        columns={
            "week": "latest_observed_week",
            "sales": "latest_sales",
        }
    )

    result["forecast_week"] = forecast_week
    result["predicted_sales_next_week"] = predicted_sales
    result["predicted_trend_class"] = predicted_trend
    result["predicted_sales_next_week"] = result["predicted_sales_next_week"].round(2)

    # optional trend direction priority for sorting/reporting
    trend_rank_map = {"rising": 2, "stable": 1, "falling": 0}
    result["trend_rank"] = result["predicted_trend_class"].map(trend_rank_map).fillna(-1)

    result = result.sort_values(
        ["predicted_sales_next_week", "product_type_name"],
        ascending=[False, True],
    ).reset_index(drop=True)

    summary = {
        "forecast_week": str(forecast_week.date()),
        "n_categories_forecasted": int(result["product_type_name"].nunique()),
        "total_predicted_sales": float(result["predicted_sales_next_week"].sum()),
        "avg_predicted_sales": float(result["predicted_sales_next_week"].mean()),
        "n_rising": int((result["predicted_trend_class"] == "rising").sum()),
        "n_stable": int((result["predicted_trend_class"] == "stable").sum()),
        "n_falling": int((result["predicted_trend_class"] == "falling").sum()),
    }

    return result, summary