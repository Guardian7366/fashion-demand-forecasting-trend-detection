from src.config import settings
from src.data.loader import load_parquet
from src.evaluation.backtesting import run_walk_forward_backtest


def run():
    modeling_table = load_parquet(settings.MODELING_TABLE_PARQUET)
    backtest_df = run_walk_forward_backtest(modeling_table)

    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.joinpath("backtests").mkdir(parents=True, exist_ok=True)

    output_path = settings.REPORTS_DIR / "backtests" / "walk_forward_results.csv"
    backtest_df.to_csv(output_path, index=False)

    print("Walk-forward backtest completed.")
    print(backtest_df)
    if not backtest_df.empty:
        print("\nAverage metrics:")
        print(backtest_df[["mae", "rmse", "wape"]].mean())