from src.config import settings
from src.data.loader import load_parquet
from src.modeling.train_trend import train_trend_model


def run():
    modeling_table = load_parquet(settings.MODELING_TABLE_PARQUET)
    result = train_trend_model(modeling_table)

    print("Trend model trained successfully.")
    print({
        "valid_f1_macro": result["valid_f1_macro"],
        "valid_balanced_accuracy": result["valid_balanced_accuracy"],
        "test_f1_macro": result["test_f1_macro"],
        "test_balanced_accuracy": result["test_balanced_accuracy"],
        "labels": result["labels"],
        "test_confusion_matrix": result["test_confusion_matrix"],
    })


if __name__ == "__main__":
    run()