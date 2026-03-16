import pandas as pd


def add_customer_mix_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    return df