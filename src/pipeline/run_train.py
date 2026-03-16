import json

from src.config import settings
from src.data.loader import load_parquet
from src.modeling.train_demand import train_demand_model


def run():
    modeling_table = load_parquet(settings.MODELING_TABLE_PARQUET)
    result = train_demand_model(modeling_table)

    with open(settings.FEATURE_COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(result["feature_cols"], f, ensure_ascii=False, indent=2)

    metadata = {
        "valid_mae": result["valid_mae"],
        "valid_rmse": result["valid_rmse"],
        "valid_wape": result["valid_wape"],
        "test_mae": result["test_mae"],
        "test_rmse": result["test_rmse"],
        "test_wape": result["test_wape"],
        "valid_naive_mae": result["valid_naive_mae"],
        "valid_naive_rmse": result["valid_naive_rmse"],
        "test_naive_mae": result["test_naive_mae"],
        "test_naive_rmse": result["test_naive_rmse"],
        "categorical_cols": result["categorical_cols"],
    }

    with open(settings.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Demand model trained successfully.")
    print(metadata)