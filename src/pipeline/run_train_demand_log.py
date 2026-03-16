from src.config import settings
from src.data.loader import load_parquet
from src.modeling.train_demand_log import train_demand_log_model


def run():
    modeling_table = load_parquet(settings.MODELING_TABLE_PARQUET)
    result = train_demand_log_model(modeling_table)

    print("Demand log model trained successfully.")
    print({
        "valid_mae": result["valid_mae"],
        "valid_rmse": result["valid_rmse"],
        "valid_wape": result["valid_wape"],
        "test_mae": result["test_mae"],
        "test_rmse": result["test_rmse"],
        "test_wape": result["test_wape"],
        "valid_naive_mae": result["valid_naive_mae"],
        "test_naive_mae": result["test_naive_mae"],
    })