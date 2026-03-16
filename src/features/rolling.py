import pandas as pd


def add_rolling_features(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    windows=None,
) -> pd.DataFrame:
    data = df.copy()
    windows = windows or [2, 4, 8, 12]

    shifted = data.groupby(group_col)[target_col].shift(1)

    for window in windows:
        grouped_shifted = shifted.groupby(data[group_col])

        data[f"{target_col}_ma_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )

        data[f"{target_col}_std_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=1).std()
        )

        data[f"{target_col}_max_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=1).max()
        )

        data[f"{target_col}_min_{window}"] = grouped_shifted.transform(
            lambda s: s.rolling(window, min_periods=1).min()
        )

    return data