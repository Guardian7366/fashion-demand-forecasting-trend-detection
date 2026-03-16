from src.features.calendar import add_calendar_features
from src.features.lags import add_lag_features
from src.features.rolling import add_rolling_features
from src.features.momentum import add_momentum_features
from src.features.pricing import add_price_features
from src.features.targets import add_regression_target, add_trend_target
from src.features.time_grid import build_complete_time_grid, fill_missing_weekly_values


def build_modeling_table(df):
    data = df.copy()

    # 1. Complete weekly grid
    data = build_complete_time_grid(
        data,
        group_col="product_type_name",
        date_col="week",
    )

    # 2. Fill missing values
    data = fill_missing_weekly_values(
        data,
        group_col="product_type_name",
        date_col="week",
    )

    # 3. Calendar
    data = add_calendar_features(data, week_col="week")

    # 4. Lags and rolling
    data = add_lag_features(
        data,
        group_col="product_type_name",
        target_col="sales",
        lags=[1, 2, 3, 4, 8, 12],
    )
    data = add_rolling_features(
        data,
        group_col="product_type_name",
        target_col="sales",
        windows=[2, 4, 8, 12],
    )

    # 5. Momentum
    data = add_momentum_features(
        data,
        group_col="product_type_name",
        sales_col="sales",
    )

    # 6. Pricing
    data = add_price_features(
        data,
        group_col="product_type_name",
    )

    # 7. Targets
    data = add_regression_target(
        data,
        group_col="product_type_name",
        target_source_col="sales",
    )
    data = add_trend_target(
        data,
        baseline_col="sales_ma_4",
        next_sales_col="target_sales_next_week",
        stable_threshold=0.15,
        min_baseline_volume=5.0,
    )

    return data