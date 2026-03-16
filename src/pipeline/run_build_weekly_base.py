import gc

from src.config import settings
from src.data.loader import load_parquet
from src.data.joins import merge_transactions_articles, merge_transactions_customers
from src.data.weekly_aggregator import (
    add_week_column,
    build_weekly_sales_features,
    build_weekly_customer_features,
    merge_weekly_feature_blocks,
)


def run():
    transactions = load_parquet(
        settings.TRANSACTIONS_PARQUET,
        columns=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"],
    )
    articles = load_parquet(
        settings.ARTICLES_PARQUET,
        columns=[
            "article_id",
            "product_type_name",
            "product_group_name",
            "garment_group_name",
            "index_group_name",
            "section_name",
            "department_name",
            "colour_group_name",
        ],
    )
    customers = load_parquet(
        settings.CUSTOMERS_PARQUET,
        columns=[
            "customer_id",
            "age",
            "club_member_status",
            "fashion_news_frequency",
            "FN",
            "Active",
        ],
    )

    transactions = add_week_column(transactions, date_col="t_dat")

    # Block 1: sales/product aggregation
    tx_articles = merge_transactions_articles(transactions, articles)
    sales_weekly = build_weekly_sales_features(tx_articles)

    del tx_articles
    gc.collect()

    # Block 2: customer-mix aggregation
    tx_customers = merge_transactions_customers(transactions, customers)
    tx_customers = tx_customers.merge(
        articles[["article_id", "product_type_name"]],
        on="article_id",
        how="left",
    )
    customer_weekly = build_weekly_customer_features(tx_customers)

    del tx_customers, transactions, articles, customers
    gc.collect()

    weekly_base = merge_weekly_feature_blocks(sales_weekly, customer_weekly)

    settings.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    weekly_base.to_parquet(settings.WEEKLY_BASE_PARQUET, index=False)

    print("weekly_base saved successfully.")
    print(weekly_base.head())
    print(weekly_base.shape)
    print("week min:", weekly_base["week"].min())
    print("week max:", weekly_base["week"].max())
    print("product_type_name nunique:", weekly_base["product_type_name"].nunique())


if __name__ == "__main__":
    run()