import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame, week_col: str = "week") -> pd.DataFrame:
    data = df.copy()
    dt = pd.to_datetime(data[week_col])

    iso = dt.dt.isocalendar()

    data["week_of_year"] = iso.week.astype(int)
    data["month"] = dt.dt.month
    data["quarter"] = dt.dt.quarter
    data["year"] = dt.dt.year

    data["is_month_start"] = dt.dt.is_month_start.astype(int)
    data["is_month_end"] = dt.dt.is_month_end.astype(int)
    data["is_quarter_start"] = dt.dt.is_quarter_start.astype(int)
    data["is_quarter_end"] = dt.dt.is_quarter_end.astype(int)
    data["is_year_start"] = dt.dt.is_year_start.astype(int)
    data["is_year_end"] = dt.dt.is_year_end.astype(int)

    data["is_q4"] = (data["quarter"] == 4).astype(int)
    data["is_q1"] = (data["quarter"] == 1).astype(int)

    data["week_sin"] = np.sin(2 * np.pi * data["week_of_year"] / 52.0)
    data["week_cos"] = np.cos(2 * np.pi * data["week_of_year"] / 52.0)

    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12.0)

    return data