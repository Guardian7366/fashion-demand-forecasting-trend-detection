from src.config import settings
from src.data.loader import load_parquet
from src.modeling.dataset_builder import build_modeling_table


def run():
    weekly_base = load_parquet(settings.WEEKLY_BASE_PARQUET)
    modeling_table = build_modeling_table(weekly_base)

    modeling_table.to_parquet(settings.MODELING_TABLE_PARQUET, index=False)

    print("modeling_table saved successfully.")
    print(modeling_table.head())
    print(modeling_table.shape)


if __name__ == "__main__":
    run()