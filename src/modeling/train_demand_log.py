import joblib
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.config import settings
from src.modeling.splitters import time_based_split
from src.evaluation.metrics import regression_metrics
from src.evaluation.baselines import evaluate_naive_lag1_forecast


def train_demand_log_model(df: pd.DataFrame):
    categorical_cols = [
        "product_group_name",
        "garment_group_name",
        "index_group_name",
        "section_name",
        "department_name",
        "colour_group_name",
    ]
    categorical_cols = [col for col in categorical_cols if col in df.columns]

    excluded_cols = {
        "week",
        "product_type_name",
        "target_sales_next_week",
        "target_trend_class",
        "trend_score",
    }

    feature_cols = [col for col in df.columns if col not in excluded_cols]

    model_df = df.copy()
    model_df = model_df.dropna(subset=["target_sales_next_week"])

    for col in categorical_cols:
        model_df[col] = model_df[col].astype("category")

    train_df, valid_df, test_df = time_based_split(model_df, date_col="week")

    X_train = train_df[feature_cols].copy()
    y_train = np.log1p(train_df["target_sales_next_week"].clip(lower=0))

    X_valid = valid_df[feature_cols].copy()
    y_valid = valid_df["target_sales_next_week"].clip(lower=0)

    X_test = test_df[feature_cols].copy()
    y_test = test_df["target_sales_next_week"].clip(lower=0)

    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
    X_valid[numeric_cols] = X_valid[numeric_cols].fillna(0)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(0)

    model = LGBMRegressor(
        n_estimators=700,
        learning_rate=0.025,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=settings.RANDOM_STATE,
        force_col_wise=True,
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_cols if categorical_cols else "auto",
    )

    valid_pred_log = model.predict(X_valid)
    test_pred_log = model.predict(X_test)

    valid_pred = np.expm1(valid_pred_log).clip(min=0)
    test_pred = np.expm1(test_pred_log).clip(min=0)

    valid_metrics = regression_metrics(y_valid, valid_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    valid_naive = evaluate_naive_lag1_forecast(valid_df)
    test_naive = evaluate_naive_lag1_forecast(test_df)

    model_path = settings.MODELS_DIR / "demand_log_model.joblib"
    features_path = settings.MODELS_DIR / "demand_log_feature_columns.json"
    metadata_path = settings.MODELS_DIR / "demand_log_metadata.json"

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)

    metadata = {
        "valid_mae": valid_metrics["mae"],
        "valid_rmse": valid_metrics["rmse"],
        "valid_wape": valid_metrics["wape"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_wape": test_metrics["wape"],
        "valid_naive_mae": valid_naive["naive_mae"],
        "valid_naive_rmse": valid_naive["naive_rmse"],
        "test_naive_mae": test_naive["naive_mae"],
        "test_naive_rmse": test_naive["naive_rmse"],
        "categorical_cols": categorical_cols,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return {
        "model": model,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        **metadata,
    }