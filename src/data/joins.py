import pandas as pd


def merge_transactions_articles(
    transactions: pd.DataFrame,
    articles: pd.DataFrame,
) -> pd.DataFrame:
    article_cols = [
        "article_id",
        "product_type_name",
        "product_group_name",
        "garment_group_name",
        "index_group_name",
        "section_name",
        "department_name",
        "colour_group_name",
    ]
    article_cols = [col for col in article_cols if col in articles.columns]

    return transactions.merge(
        articles[article_cols],
        on="article_id",
        how="left",
    )


def merge_transactions_customers(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    customer_cols = [
        "customer_id",
        "age",
        "club_member_status",
        "fashion_news_frequency",
        "FN",
        "Active",
    ]
    customer_cols = [col for col in customer_cols if col in customers.columns]

    return transactions.merge(
        customers[customer_cols],
        on="customer_id",
        how="left",
    )