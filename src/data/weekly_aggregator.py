import pandas as pd


def add_week_column(df: pd.DataFrame, date_col: str = "t_dat") -> pd.DataFrame:
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data["week"] = data[date_col].dt.to_period("W").apply(lambda x: x.start_time)
    return data


def build_weekly_sales_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates transaction + article data into weekly category-level sales features.
    This aggregation avoids joining customers too early.
    """
    grouped = df.groupby(["week", "product_type_name"], dropna=False)

    weekly = grouped.agg(
        sales=("article_id", "size"),
        unique_articles=("article_id", "nunique"),
        avg_price=("price", "mean"),
        median_price=("price", "median"),
        price_std=("price", "std"),
        online_share=("sales_channel_id", lambda s: (s == 2).mean()),
        store_share=("sales_channel_id", lambda s: (s == 1).mean()),
        product_group_name=("product_group_name", "first"),
        garment_group_name=("garment_group_name", "first"),
        index_group_name=("index_group_name", "first"),
        section_name=("section_name", "first"),
        department_name=("department_name", "first"),
        colour_group_name=("colour_group_name", "first"),
    ).reset_index()

    return weekly.sort_values(["product_type_name", "week"]).reset_index(drop=True)


def build_weekly_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates transaction + article + customer data into weekly customer-mix features.
    This should run separately from sales aggregation to reduce memory pressure.
    """
    grouped = df.groupby(["week", "product_type_name"], dropna=False)

    weekly = grouped.agg(
        unique_customers=("customer_id", "nunique"),
        avg_buyer_age=("age", "mean"),
        pct_active_buyers=("Active", lambda s: s.fillna(0).mean()),
        pct_fn_buyers=("FN", lambda s: s.fillna(0).mean()),
        pct_regular_news_buyers=(
            "fashion_news_frequency",
            lambda s: s.astype(str).str.lower().eq("regularly").mean(),
        ),
        pct_club_active=(
            "club_member_status",
            lambda s: s.astype(str).str.upper().eq("ACTIVE").mean(),
        ),
    ).reset_index()

    return weekly.sort_values(["product_type_name", "week"]).reset_index(drop=True)


def merge_weekly_feature_blocks(
    sales_weekly: pd.DataFrame,
    customer_weekly: pd.DataFrame,
) -> pd.DataFrame:
    weekly = sales_weekly.merge(
        customer_weekly,
        on=["week", "product_type_name"],
        how="left",
    )

    return weekly.sort_values(["product_type_name", "week"]).reset_index(drop=True)