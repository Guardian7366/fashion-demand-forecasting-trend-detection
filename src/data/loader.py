import pandas as pd


def load_csv(path, usecols=None, dtype=None, parse_dates=None):
    return pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype,
        parse_dates=parse_dates,
    )


def load_parquet(path, columns=None):
    return pd.read_parquet(path, columns=columns)