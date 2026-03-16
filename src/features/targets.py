import numpy as np
import pandas as pd


def add_regression_target(
    df: pd.DataFrame,
    group_col: str = "product_type_name",
    target_source_col: str = "sales",
) -> pd.DataFrame:
    data = df.copy()
    data["target_sales_next_week"] = (
        data.groupby(group_col)[target_source_col].shift(-1)
    )
    return data


def add_trend_target(
    df: pd.DataFrame,
    baseline_col: str = "sales_ma_4",
    next_sales_col: str = "target_sales_next_week",
    stable_threshold: float = 0.15,
    min_baseline_volume: float = 5.0,
) -> pd.DataFrame:
    data = df.copy()

    baseline = data[baseline_col].fillna(0)
    next_sales = data[next_sales_col].fillna(0)

    trend_score = np.where(
        baseline >= min_baseline_volume,
        (next_sales - baseline) / (baseline + 1e-6),
        0.0,
    )

    abs_change = next_sales - baseline

    rising_mask = (trend_score > stable_threshold) | (
        (baseline < min_baseline_volume) & (abs_change >= 2)
    )
    falling_mask = (trend_score < -stable_threshold) | (
        (baseline < min_baseline_volume) & (abs_change <= -2)
    )

    data["trend_score"] = trend_score
    data["target_trend_class"] = np.select(
        [rising_mask, falling_mask],
        ["rising", "falling"],
        default="stable",
    )

    return data