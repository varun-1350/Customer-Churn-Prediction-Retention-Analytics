
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import csr_matrix, save_npz


ROOT = Path(__file__).resolve().parents[2]

CONFIGS = {
    "ibm_telco": {
        "path": ROOT / "data/processed/ibm_telco_cleaned.csv",
        "target": "churn",
        "exclude": []
    },
    "cell2cell": {
        "path": ROOT / "data/processed/cell2cell_cleaned.csv",
        "target": "churn",
        "exclude": [
            "retention_calls",
            "retention_offers_accepted",
            "made_call_to_retention_team",
            "service_area"
        ]
    }
}

OUTPUT = ROOT / "data/processed/stage4"


def normalize_target(series):
    mapping = {
        "yes": 1, "no": 0,
        "true": 1, "false": 0,
        "1": 1, "0": 0
    }

    result = series.astype(str).str.strip().str.lower().map(mapping)

    if result.isna().any():
        unknown = series[result.isna()].unique().tolist()
        raise ValueError(f"Unknown target values: {unknown}")

    return result.astype(int)


def is_identifier(column, series):
    name = column.lower()

    known_id_names = {
        "customerid", "customer_id",
        "subscriber_id", "account_id",
        "accountid", "record_id",
        "id"
    }

    if name in known_id_names:
        return True

    # Exclude ID-like columns only when almost every
    # row has a distinct value.
    if "id" in name and series.nunique(dropna=True) > 0.90 * len(series):
        return True

    return False


def prepare_dataset(name, config):
    df = pd.read_csv(config["path"])
    target = config["target"]

    y = normalize_target(df[target])

    excluded = set(config["exclude"] + [target])

    for col in df.columns:
        if col != target and is_identifier(col, df[col]):
            excluded.add(col)

    X = df.drop(columns=list(excluded), errors="ignore").copy()

    # Remove columns containing no usable values.
    X = X.dropna(axis=1, how="all")

    # Treat low-cardinality numerical variables as categorical.
    categorical = []
    numerical = []

    for col in X.columns:
        if (
            pd.api.types.is_object_dtype(X[col])
            or pd.api.types.is_bool_dtype(X[col])
            or X[col].nunique(dropna=True) <= 10
        ):
            categorical.append(col)
            X[col] = X[col].astype("object")
        else:
            numerical.append(col)

    # Ensure numerical columns are numeric.
    for col in numerical:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Remove columns that became entirely missing.
    numerical = [
        c for c in numerical if X[c].notna().any()
    ]
    categorical = [
        c for c in categorical if X[c].notna().any()
    ]

    X = X[numerical + categorical]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ))
    ])

    transformers = []

    if numerical:
        transformers.append(
            ("numeric", numeric_pipeline, numerical)
        )

    if categorical:
        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # Fit only on training data to prevent preprocessing leakage.
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    out = OUTPUT / name
    out.mkdir(parents=True, exist_ok=True)

    # Convert dense arrays to sparse CSR matrices when necessary.
    if not hasattr(X_train_transformed, "tocsr"):
        X_train_transformed = csr_matrix(X_train_transformed)

    if not hasattr(X_test_transformed, "tocsr"):
        X_test_transformed = csr_matrix(X_test_transformed)

    save_npz(
        out / "X_train.npz",
        X_train_transformed
    )

    save_npz(
        out / "X_test.npz",
        X_test_transformed
    )

    y_train.to_csv(out / "y_train.csv", index=False)
    y_test.to_csv(out / "y_test.csv", index=False)

    joblib.dump(
        preprocessor,
        out / "preprocessor.joblib"
    )

    feature_names = preprocessor.get_feature_names_out()

    pd.DataFrame({
        "feature": feature_names
    }).to_csv(
        out / "transformed_feature_names.csv",
        index=False
    )

    metadata = {
        "dataset": name,
        "original_rows": len(df),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "original_features": len(X.columns),
        "numeric_features": numerical,
        "categorical_features": categorical,
        "excluded_features": sorted(excluded),
        "transformed_features": len(feature_names),
        "random_state": 42,
        "test_size": 0.20,
        "target": target
    }

    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nCompleted: {name}")
    print(json.dumps(metadata, indent=4))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, config in CONFIGS.items():
        prepare_dataset(name, config)


if __name__ == "__main__":
    main()
