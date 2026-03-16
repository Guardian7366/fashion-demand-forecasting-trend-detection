from src.pipeline.run_prepare_data import run as run_prepare_data
from src.pipeline.run_build_weekly_base import run as run_build_weekly_base
from src.pipeline.run_build_features import run as run_build_features
from src.pipeline.run_train import run as run_train
from src.pipeline.run_train_demand_log import run as run_train_demand_log
from src.pipeline.run_train_trend import run as run_train_trend
from src.pipeline.run_backtest import run as run_backtest
from src.pipeline.run_inference import run as run_inference


def main():
    run_prepare_data()
    run_build_weekly_base()
    run_build_features()
    run_train()
    run_train_demand_log()
    run_train_trend()
    run_backtest()
    run_inference()


if __name__ == "__main__":
    main()