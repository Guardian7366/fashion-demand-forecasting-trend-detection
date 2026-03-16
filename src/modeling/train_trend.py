import joblib
import json
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix

from src.config import settings
from src.modeling.splitters import time_based_split
from src.evaluation.metrics import classification_metrics


def train_trend_model(df: pd.DataFrame):
    categorical_cols = [
        "product_group_name",
        "garment_group_name",
        "index_group_name",
        "section_name",
        "department_name",
        "colour_group_name",
    ]
    categorical_cols = [col for col in categorical_cols if col in df.columns]

    excluded_cols = {
        "week",
        "product_type_name",
        "target_sales_next_week",
        "target_trend_class",
        "trend_score",   # <- MUY IMPORTANTE
    }

    feature_cols = [col for col in df.columns if col not in excluded_cols]

    model_df = df.copy()
    model_df = model_df.dropna(subset=["target_trend_class"])

    for col in categorical_cols:
        model_df[col] = model_df[col].astype("category")

    train_df, valid_df, test_df = time_based_split(model_df, date_col="week")

    X_train = train_df[feature_cols].copy()
    y_train = train_df["target_trend_class"]

    X_valid = valid_df[feature_cols].copy()
    y_valid = valid_df["target_trend_class"]

    X_test = test_df[feature_cols].copy()
    y_test = test_df["target_trend_class"]

    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
    X_valid[numeric_cols] = X_valid[numeric_cols].fillna(0)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(0)

    model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=settings.RANDOM_STATE,
        force_col_wise=True,
        class_weight="balanced",
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_cols if categorical_cols else "auto",
    )

    valid_pred = model.predict(X_valid)
    test_pred = model.predict(X_test)

    valid_metrics = classification_metrics(y_valid, valid_pred)
    test_metrics = classification_metrics(y_test, test_pred)

    labels = sorted(model_df["target_trend_class"].dropna().unique().tolist())
    test_conf_matrix = confusion_matrix(y_test, test_pred, labels=labels).tolist()

    model_path = settings.MODELS_DIR / "trend_model.joblib"
    features_path = settings.MODELS_DIR / "trend_feature_columns.json"
    metadata_path = settings.MODELS_DIR / "trend_metadata.json"

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)

    metadata = {
        "valid_f1_macro": valid_metrics["f1_macro"],
        "valid_balanced_accuracy": valid_metrics["balanced_accuracy"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "labels": labels,
        "test_confusion_matrix": test_conf_matrix,
        "categorical_cols": categorical_cols,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return {
        "model": model,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        **metadata,
    }