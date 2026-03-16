import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_naive_lag1_forecast(
    df,
    target_col: str = "target_sales_next_week",
    naive_col: str = "sales_lag_1",
):
    data = df.copy()
    data = data.dropna(subset=[target_col, naive_col])

    if data.empty:
        return {
            "naive_mae": np.nan,
            "naive_rmse": np.nan,
        }

    y_true = data[target_col]
    y_pred = data[naive_col]

    return {
        "naive_mae": mean_absolute_error(y_true, y_pred),
        "naive_rmse": mean_squared_error(y_true, y_pred) ** 0.5,
    }