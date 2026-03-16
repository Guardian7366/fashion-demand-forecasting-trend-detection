import json

from src.config import settings
from src.data.loader import load_parquet
from src.modeling.inference import run_inference


def run():
    modeling_table = load_parquet(settings.MODELING_TABLE_PARQUET)

    settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    forecast_df, summary = run_inference(modeling_table)

    forecast_df.to_csv(settings.FORECAST_OUTPUT_PATH, index=False)

    top_demand = forecast_df.sort_values(
        "predicted_sales_next_week", ascending=False
    ).head(20)
    top_demand.to_csv(settings.TOP_DEMAND_OUTPUT_PATH, index=False)

    top_rising = (
        forecast_df[forecast_df["predicted_trend_class"] == "rising"]
        .sort_values("predicted_sales_next_week", ascending=False)
        .head(20)
    )
    top_rising.to_csv(settings.TOP_RISING_OUTPUT_PATH, index=False)

    top_falling = (
        forecast_df[forecast_df["predicted_trend_class"] == "falling"]
        .sort_values("predicted_sales_next_week", ascending=False)
        .head(20)
    )
    top_falling.to_csv(settings.TOP_FALLING_OUTPUT_PATH, index=False)

    with open(settings.INFERENCE_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Inference completed successfully.")
    print("\nSummary:")
    print(summary)

    print("\nTop 10 forecasted categories:")
    print(
        forecast_df[
            [
                "product_type_name",
                "forecast_week",
                "predicted_sales_next_week",
                "predicted_trend_class",
            ]
        ].head(10)
    )

    print(f"\nSaved files:")
    print(settings.FORECAST_OUTPUT_PATH)
    print(settings.TOP_DEMAND_OUTPUT_PATH)
    print(settings.TOP_RISING_OUTPUT_PATH)
    print(settings.TOP_FALLING_OUTPUT_PATH)
    print(settings.INFERENCE_SUMMARY_PATH)


if __name__ == "__main__":
    run()