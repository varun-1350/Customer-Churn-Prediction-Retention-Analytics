
from pathlib import Path
import json

import pandas as pd
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/stage4"

DATASETS = ["ibm_telco", "cell2cell"]

FORBIDDEN_FEATURES = {
    "churn",
    "customerid",
    "customer_id",
    "retention_calls",
    "retention_offers_accepted",
    "made_call_to_retention_team",
    "service_area"
}


def validate_dataset(name):
    folder = BASE / name

    required = [
        "X_train.npz",
        "X_test.npz",
        "y_train.csv",
        "y_test.csv",
        "metadata.json",
        "transformed_feature_names.csv"
    ]

    missing = [
        f for f in required if not (folder / f).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"{name}: Missing files: {missing}"
        )

    X_train = load_npz(folder / "X_train.npz")
    X_test = load_npz(folder / "X_test.npz")

    y_train = pd.read_csv(folder / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(folder / "y_test.csv").iloc[:, 0]

    metadata = json.loads(
        (folder / "metadata.json").read_text()
    )

    features = pd.read_csv(
        folder / "transformed_feature_names.csv"
    )["feature"].astype(str)

    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)

    assert X_train.shape[1] == X_test.shape[1]
    assert X_train.shape[1] == len(features)

    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})

    assert y_train.nunique() == 2
    assert y_test.nunique() == 2

    assert not features.duplicated().any()

    # Check feature names for obvious leakage.
    suspicious = []

    for feature in features:
        normalized = feature.lower()

        for forbidden in FORBIDDEN_FEATURES:
            if forbidden in normalized:
                suspicious.append(feature)
                break

    if suspicious:
        raise ValueError(
            f"{name}: Suspicious transformed features: "
            f"{suspicious}"
        )

    print(f"\n{'=' * 45}")
    print(f"VALIDATION: {name.upper()}")
    print(f"{'=' * 45}")

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("Training churn rate:", round(y_train.mean(), 4))
    print("Testing churn rate:", round(y_test.mean(), 4))

    print("Original features:", metadata["original_features"])
    print("Transformed features:", len(features))

    print("Excluded features:", metadata["excluded_features"])

    print("All structural checks passed.")


def main():
    for dataset in DATASETS:
        validate_dataset(dataset)

    print("\nAll dataset validation checks passed.")


if __name__ == "__main__":
    main()
