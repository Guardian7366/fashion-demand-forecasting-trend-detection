import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, balanced_accuracy_score


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5

    denom = np.abs(y_true).sum()
    if denom == 0:
        wape = np.nan
    else:
        wape = np.abs(y_true - y_pred).sum() / denom

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "wape": float(wape) if not np.isnan(wape) else np.nan,
    }


def classification_metrics(y_true, y_pred):
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }