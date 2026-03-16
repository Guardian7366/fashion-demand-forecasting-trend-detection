from src.config import settings
from src.data.loader import load_csv
from src.data.validator import summarize_dataframe, validate_required_columns
from src.data.type_casting import (
    cast_transactions_types,
    cast_articles_types,
    cast_customers_types,
)


def run():
    transactions = load_csv(settings.TRANSACTIONS_CSV)
    articles = load_csv(settings.ARTICLES_CSV)
    customers = load_csv(settings.CUSTOMERS_CSV)

    validate_required_columns(
        transactions,
        ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"],
        "transactions",
    )
    validate_required_columns(
        articles,
        ["article_id", "product_type_name", "product_group_name", "garment_group_name"],
        "articles",
    )
    validate_required_columns(
        customers,
        ["customer_id", "age", "club_member_status", "fashion_news_frequency"],
        "customers",
    )

    transactions = cast_transactions_types(transactions)
    articles = cast_articles_types(articles)
    customers = cast_customers_types(customers)

    summarize_dataframe(transactions, "TRANSACTIONS")
    summarize_dataframe(articles, "ARTICLES")
    summarize_dataframe(customers, "CUSTOMERS")

    settings.INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    transactions.to_parquet(settings.TRANSACTIONS_PARQUET, index=False)
    articles.to_parquet(settings.ARTICLES_PARQUET, index=False)
    customers.to_parquet(settings.CUSTOMERS_PARQUET, index=False)

    print("\nTyped parquet files saved successfully.")


if __name__ == "__main__":
    run()