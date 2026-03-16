import pandas as pd


def add_lag_features(df: pd.DataFrame, group_col: str, target_col: str, lags=None) -> pd.DataFrame:
    df = df.copy()
    lags = lags or [1, 2, 3, 4, 8, 12]

    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)

    return df