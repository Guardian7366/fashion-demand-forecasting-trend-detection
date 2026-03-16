def summarize_dataframe(df, name: str) -> None:
    print(f"\n{name}")
    print("=" * len(name))
    print("shape:", df.shape)
    print(df.head())
    print("\ndtypes:")
    print(df.dtypes)


def validate_required_columns(df, required_columns, name: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")