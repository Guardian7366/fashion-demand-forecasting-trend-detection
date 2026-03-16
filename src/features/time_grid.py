import pandas as pd


def build_complete_time_grid(
    df: pd.DataFrame,
    group_col: str = "product_type_name",
    date_col: str = "week",
) -> pd.DataFrame:
    """
    Builds a complete weekly calendar grid for every category.
    Ensures each group has one row per calendar week between global min/max.
    """
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])

    all_groups = (
        data[group_col]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
    )

    min_week = data[date_col].min()
    max_week = data[date_col].max()

    all_weeks = pd.date_range(start=min_week, end=max_week, freq="W-MON")

    grid = pd.MultiIndex.from_product(
        [all_groups, all_weeks],
        names=[group_col, date_col],
    ).to_frame(index=False)

    merged = grid.merge(
        data,
        on=[group_col, date_col],
        how="left",
    )

    return merged


def fill_missing_weekly_values(
    df: pd.DataFrame,
    zero_fill_cols=None,
    ffill_cols=None,
    default_fill_map=None,
    group_col: str = "product_type_name",
    date_col: str = "week",
) -> pd.DataFrame:
    """
    Fills missing values after building the full weekly grid.
    """
    data = df.copy()
    data = data.sort_values([group_col, date_col]).reset_index(drop=True)

    zero_fill_cols = zero_fill_cols or [
        "sales",
        "unique_customers",
        "unique_articles",
        "online_share",
        "store_share",
    ]

    ffill_cols = ffill_cols or [
        "avg_price",
        "median_price",
        "price_std",
        "avg_buyer_age",
        "product_group_name",
        "garment_group_name",
        "index_group_name",
        "section_name",
        "department_name",
        "colour_group_name",
    ]

    default_fill_map = default_fill_map or {
        "avg_price": 0.0,
        "median_price": 0.0,
        "price_std": 0.0,
        "avg_buyer_age": 0.0,
        "product_group_name": "Unknown",
        "garment_group_name": "Unknown",
        "index_group_name": "Unknown",
        "section_name": "Unknown",
        "department_name": "Unknown",
        "colour_group_name": "Unknown",
    }

    existing_zero_cols = [col for col in zero_fill_cols if col in data.columns]
    existing_ffill_cols = [col for col in ffill_cols if col in data.columns]

    for col in existing_zero_cols:
        data[col] = data[col].fillna(0)

    if existing_ffill_cols:
        data[existing_ffill_cols] = (
            data.groupby(group_col)[existing_ffill_cols]
            .ffill()
        )

    for col, value in default_fill_map.items():
        if col in data.columns:
            data[col] = data[col].fillna(value)

    if "online_share" in data.columns:
        data["online_share"] = data["online_share"].clip(0, 1)

    if "store_share" in data.columns:
        data["store_share"] = data["store_share"].clip(0, 1)

    return data