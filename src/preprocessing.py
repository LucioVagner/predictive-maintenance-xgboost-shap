import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Machine failure"
DROP_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


def load_data(filepath):
    return pd.read_csv(filepath)


def validate_features(df):
    missing = [column for column in FEATURE_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}")
    features = df[FEATURE_COLUMNS].copy()
    if features.empty:
        raise ValueError("No rows to process.")

    categories = features["Type"].astype("string").str.strip()
    if categories.isna().any() or categories.eq("").any():
        raise ValueError("Type must not be missing or blank.")
    features["Type"] = categories

    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(features[column], errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid or missing numeric values in {column}.")
        features[column] = values
    return features


def clean_data(df):
    X, y = split_features_target(df)
    return X.assign(**{TARGET_COLUMN: y})


def split_features_target(df):
    if TARGET_COLUMN not in df:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    X = validate_features(df)
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
    if not y.isin([0, 1]).all():
        raise ValueError("Machine failure must contain only 0 and 1.")
    return X, y.astype(int)


def split_train_test(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor():
    return ColumnTransformer(
        [("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
         ("sensor", "passthrough", NUMERIC_FEATURES)],
        verbose_feature_names_out=False,
    )
