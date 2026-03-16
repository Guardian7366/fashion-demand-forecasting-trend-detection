def time_based_split(df, date_col="week", train_ratio=0.7, valid_ratio=0.15):
    df = df.sort_values(date_col).reset_index(drop=True)

    unique_dates = sorted(df[date_col].dropna().unique())
    n_dates = len(unique_dates)

    train_end = int(n_dates * train_ratio)
    valid_end = int(n_dates * (train_ratio + valid_ratio))

    train_dates = set(unique_dates[:train_end])
    valid_dates = set(unique_dates[train_end:valid_end])
    test_dates = set(unique_dates[valid_end:])

    train_df = df[df[date_col].isin(train_dates)].copy()
    valid_df = df[df[date_col].isin(valid_dates)].copy()
    test_df = df[df[date_col].isin(test_dates)].copy()

    return train_df, valid_df, test_df