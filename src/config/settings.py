from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
OUTPUTS_DIR = ROOT_DIR / "outputs"

TRANSACTIONS_CSV = RAW_DATA_DIR / "transactions_train.csv"
ARTICLES_CSV = RAW_DATA_DIR / "articles.csv"
CUSTOMERS_CSV = RAW_DATA_DIR / "customers.csv"

TRANSACTIONS_PARQUET = INTERIM_DATA_DIR / "transactions.parquet"
ARTICLES_PARQUET = INTERIM_DATA_DIR / "articles.parquet"
CUSTOMERS_PARQUET = INTERIM_DATA_DIR / "customers.parquet"

WEEKLY_BASE_PARQUET = PROCESSED_DATA_DIR / "weekly_base.parquet"
FEATURE_STORE_PARQUET = PROCESSED_DATA_DIR / "feature_store.parquet"
MODELING_TABLE_PARQUET = PROCESSED_DATA_DIR / "modeling_table.parquet"

DEMAND_MODEL_PATH = MODELS_DIR / "demand_model.joblib"
TREND_MODEL_PATH = MODELS_DIR / "trend_model.joblib"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
MODEL_METADATA_PATH = MODELS_DIR / "metadata.json"

DEMAND_LOG_MODEL_PATH = MODELS_DIR / "demand_log_model.joblib"
DEMAND_LOG_FEATURE_COLUMNS_PATH = MODELS_DIR / "demand_log_feature_columns.json"
DEMAND_LOG_METADATA_PATH = MODELS_DIR / "demand_log_metadata.json"

TREND_FEATURE_COLUMNS_PATH = MODELS_DIR / "trend_feature_columns.json"
TREND_METADATA_PATH = MODELS_DIR / "trend_metadata.json"

FORECAST_OUTPUT_PATH = OUTPUTS_DIR / "forecast_next_week.csv"
TOP_RISING_OUTPUT_PATH = OUTPUTS_DIR / "top_rising_categories.csv"
TOP_FALLING_OUTPUT_PATH = OUTPUTS_DIR / "top_falling_categories.csv"
TOP_DEMAND_OUTPUT_PATH = OUTPUTS_DIR / "top_demand_categories.csv"
INFERENCE_SUMMARY_PATH = OUTPUTS_DIR / "inference_summary.json"

RANDOM_STATE = 42
TARGET_COLUMN = "target_sales_next_week"
TREND_TARGET_COLUMN = "target_trend_class"
GROUP_COLUMN = "product_type_name"
DATE_COLUMN = "week"