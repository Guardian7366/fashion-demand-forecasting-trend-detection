import numpy as np
import pandas as pd


def add_momentum_features(
    df: pd.DataFrame,
    group_col: str = "product_type_name",
    sales_col: str = "sales",
) -> pd.DataFrame:
    data = df.copy()

    lag_1 = data.groupby(group_col)[sales_col].shift(1)
    lag_2 = data.groupby(group_col)[sales_col].shift(2)

    ma_4_col = f"{sales_col}_ma_4"
    ma_8_col = f"{sales_col}_ma_8"
    std_4_col = f"{sales_col}_std_4"
    std_8_col = f"{sales_col}_std_8"

    data["sales_momentum_1"] = lag_1 - lag_2

    if ma_4_col in data.columns:
        data["sales_momentum_4"] = lag_1 - data[ma_4_col]
        data["sales_ratio_to_ma4"] = lag_1 / (data[ma_4_col] + 1e-6)
    else:
        data["sales_momentum_4"] = np.nan
        data["sales_ratio_to_ma4"] = np.nan

    if ma_8_col in data.columns:
        data["sales_momentum_8"] = lag_1 - data[ma_8_col]
        data["sales_ratio_to_ma8"] = lag_1 / (data[ma_8_col] + 1e-6)
    else:
        data["sales_momentum_8"] = np.nan
        data["sales_ratio_to_ma8"] = np.nan

    if std_4_col in data.columns:
        data["sales_cv_4"] = data[std_4_col] / (data[ma_4_col] + 1e-6)
    else:
        data["sales_cv_4"] = np.nan

    if std_8_col in data.columns:
        data["sales_cv_8"] = data[std_8_col] / (data[ma_8_col] + 1e-6)
    else:
        data["sales_cv_8"] = np.nan

    data["sales_acceleration"] = data["sales_momentum_1"] - data["sales_momentum_4"]

    return data