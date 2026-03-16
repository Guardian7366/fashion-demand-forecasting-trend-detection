import pandas as pd
from lightgbm import LGBMRegressor

from src.config import settings
from src.evaluation.metrics import regression_metrics


def generate_walk_forward_splits(
    df: pd.DataFrame,
    date_col: str = "week",
    min_train_periods: int = 52,
    test_periods: int = 4,
    step_size: int = 4,
):
    unique_dates = sorted(pd.to_datetime(df[date_col].dropna().unique()))

    splits = []
    train_end_idx = min_train_periods

    while train_end_idx + test_periods <= len(unique_dates):
        train_dates = unique_dates[:train_end_idx]
        test_dates = unique_dates[train_end_idx: train_end_idx + test_periods]

        splits.append((set(train_dates), set(test_dates)))
        train_end_idx += step_size

    return splits


def run_walk_forward_backtest(
    df: pd.DataFrame,
    date_col: str = "week",
    target_col: str = "target_sales_next_week",
):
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
    model_df = model_df.dropna(subset=[target_col])

    for col in categorical_cols:
        model_df[col] = model_df[col].astype("category")

    splits = generate_walk_forward_splits(model_df, date_col=date_col)

    rows = []

    for fold_idx, (train_dates, test_dates) in enumerate(splits, start=1):
        train_df = model_df[model_df[date_col].isin(train_dates)].copy()
        test_df = model_df[model_df[date_col].isin(test_dates)].copy()

        if train_df.empty or test_df.empty:
            continue

        X_train = train_df[feature_cols].copy()
        y_train = train_df[target_col]

        X_test = test_df[feature_cols].copy()
        y_test = test_df[target_col]

        numeric_cols = [col for col in feature_cols if col not in categorical_cols]
        X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
        X_test[numeric_cols] = X_test[numeric_cols].fillna(0)

        model = LGBMRegressor(
            n_estimators=500,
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

        pred = model.predict(X_test)
        fold_metrics = regression_metrics(y_test, pred)

        rows.append({
            "fold": fold_idx,
            "train_start": min(train_dates),
            "train_end": max(train_dates),
            "test_start": min(test_dates),
            "test_end": max(test_dates),
            "mae": fold_metrics["mae"],
            "rmse": fold_metrics["rmse"],
            "wape": fold_metrics["wape"],
        })

    return pd.DataFrame(rows)