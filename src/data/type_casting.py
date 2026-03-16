import pandas as pd


def cast_transactions_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["t_dat"] = pd.to_datetime(df["t_dat"], errors="coerce")
    df["article_id"] = pd.to_numeric(df["article_id"], downcast="integer")
    df["price"] = pd.to_numeric(df["price"], downcast="float")
    df["sales_channel_id"] = pd.to_numeric(df["sales_channel_id"], downcast="integer")
    return df


def cast_articles_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["article_id"] = pd.to_numeric(df["article_id"], downcast="integer")
    return df


def cast_customers_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], downcast="integer", errors="coerce")
    if "FN" in df.columns:
        df["FN"] = pd.to_numeric(df["FN"], downcast="float", errors="coerce")
    if "Active" in df.columns:
        df["Active"] = pd.to_numeric(df["Active"], downcast="float", errors="coerce")
    return df