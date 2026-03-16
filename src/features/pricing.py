import pandas as pd


def add_price_features(df: pd.DataFrame, group_col: str = "product_type_name") -> pd.DataFrame:
    data = df.copy()

    data["avg_price_lag_1"] = data.groupby(group_col)["avg_price"].shift(1)
    data["avg_price_lag_4"] = data.groupby(group_col)["avg_price"].shift(4)

    data["avg_price_change_1"] = data["avg_price"] - data["avg_price_lag_1"]
    data["avg_price_change_4"] = data["avg_price"] - data["avg_price_lag_4"]

    data["avg_price_pct_change_1"] = data.groupby(group_col)["avg_price"].pct_change()
    data["avg_price_pct_change_4"] = data.groupby(group_col)["avg_price"].pct_change(4)

    shifted_price = data.groupby(group_col)["avg_price"].shift(1)
    grouped_shifted_price = shifted_price.groupby(data[group_col])

    data["avg_price_ma_4"] = grouped_shifted_price.transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    data["avg_price_std_4"] = grouped_shifted_price.transform(
        lambda s: s.rolling(4, min_periods=1).std()
    )

    data["price_ratio_to_ma4"] = data["avg_price_lag_1"] / (data["avg_price_ma_4"] + 1e-6)

    return data