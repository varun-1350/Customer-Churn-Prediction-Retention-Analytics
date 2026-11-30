
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import issparse


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data/processed"
STAGE4_ROOT = DATA_ROOT / "stage4"
STAGE5_ROOT = ROOT / "reports/stage5"

CONFIG = {
    "ibm_telco": {
        "dataset_file": "ibm_telco_cleaned.csv",
        "model": "logistic_regression",
        "revenue_column": "monthlycharges",
    },
    "cell2cell": {
        "dataset_file": "cell2cell_cleaned.csv",
        "model": "xgboost",
        "revenue_column": "monthly_revenue",
    },
}


def load_selected_threshold(dataset, model_name):
    path = (
        STAGE5_ROOT
        / dataset
        / "threshold_analysis"
        / "threshold_comparison.json"
    )

    with open(path, "r") as file:
        results = json.load(file)

    for result in results:
        if result["model"] == model_name:
            return float(result["selected_threshold"])

    raise ValueError(
        f"Threshold not found for {dataset}/{model_name}"
    )


def load_model_and_preprocessor(dataset, model_name):
    model_path = (
        STAGE5_ROOT
        / dataset
        / "threshold_analysis"
        / f"{model_name}_final.joblib"
    )

    preprocessor_path = (
        STAGE4_ROOT
        / dataset
        / "preprocessor.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not preprocessor_path.exists():
        raise FileNotFoundError(preprocessor_path)

    return (
        joblib.load(model_path),
        joblib.load(preprocessor_path)
    )


def get_record_ids(df):
    candidates = [
        "customerid",
        "customer_id",
        "subscriber_id",
        "subscriberid",
    ]

    for column in candidates:
        if column in df.columns:
            return df[column].astype(str)

    # Fallback: stable row references within this source file.
    return pd.Series(
        [f"record_{i + 1:06d}" for i in range(len(df))]
    )


def assign_risk_level(probability):
    if probability >= 0.70:
        return "Critical"

    if probability >= 0.50:
        return "High"

    if probability >= 0.30:
        return "Moderate"

    return "Low"


def process_dataset(dataset, config):
    print(f"\n{'=' * 55}")
    print(f"RETENTION INTELLIGENCE: {dataset.upper()}")
    print(f"{'=' * 55}")

    source_path = (
        DATA_ROOT / config["dataset_file"]
    )

    df = pd.read_csv(source_path)

    model_name = config["model"]
    revenue_column = config["revenue_column"]

    if revenue_column not in df.columns:
        raise ValueError(
            f"Revenue column '{revenue_column}' "
            f"not found in {dataset}"
        )

    model, preprocessor = load_model_and_preprocessor(
        dataset,
        model_name
    )

    # Reuse the exact input columns that the Stage 4
    # preprocessor was fitted with.
    expected_columns = getattr(
        preprocessor,
        "feature_names_in_",
        None
    )

    if expected_columns is None:
        raise ValueError(
            "Preprocessor does not expose feature_names_in_. "
            "Inspect the Stage 4 feature engineering pipeline "
            "before scoring to avoid mismatched features."
        )

    X_raw = df.reindex(
        columns=list(expected_columns)
    )

    if X_raw.isna().all(axis=0).any():
        missing_columns = X_raw.columns[
            X_raw.isna().all(axis=0)
        ].tolist()

        raise ValueError(
            f"Entire input columns are missing: {missing_columns}"
        )

    print("\nChecking numerical preprocessing columns...")

    for name, transformer, columns in preprocessor.transformers_:
        if name == "numeric":
            print("\nNumerical columns:")

            for column in columns:
                values = X_raw[column]

                converted = pd.to_numeric(
                    values,
                    errors="coerce"
                )

                invalid = values.notna() & converted.isna()

                if invalid.any():
                    print(f"\nProblem column: {column}")
                    print("Invalid values:")
                    print(values[invalid].value_counts().head(10))

    # Original transformation
    X_transformed = preprocessor.transform(X_raw)

    probabilities = model.predict_proba(
        X_transformed
    )[:, 1]

    threshold = load_selected_threshold(
        dataset,
        model_name
    )

    revenue = pd.to_numeric(
        df[revenue_column],
        errors="coerce"
    ).fillna(0)

    # Negative revenue is not counted as positive revenue exposure.
    positive_revenue = revenue.clip(lower=0)

    results = pd.DataFrame({
        "customer_record_id": get_record_ids(df),
        "churn_probability": probabilities,
        "risk_level": [
            assign_risk_level(p)
            for p in probabilities
        ],
        "selected_model": model_name,
        "selected_threshold": threshold,
        "retention_attention": probabilities >= threshold,
        "monthly_revenue": revenue,
        "estimated_monthly_revenue_at_risk": (
            positive_revenue * probabilities
        )
    })

    results = results.sort_values(
        [
            "estimated_monthly_revenue_at_risk",
            "churn_probability"
        ],
        ascending=False
    ).reset_index(drop=True)

    results.insert(
        0,
        "priority_rank",
        np.arange(1, len(results) + 1)
    )

    output_dir = (
        ROOT / "reports" / "stage6" / dataset
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "customer_risk_scores.csv",
        index=False
    )

    attention_list = results[
        results["retention_attention"]
    ].copy()

    attention_list.to_csv(
        output_dir / "retention_attention_list.csv",
        index=False
    )

    summary = {
        "dataset": dataset,
        "model": model_name,
        "customers_scored": int(len(results)),
        "selected_threshold": threshold,
        "customers_requiring_attention": int(
            results["retention_attention"].sum()
        ),
        "critical_customers": int(
            (results["risk_level"] == "Critical").sum()
        ),
        "high_customers": int(
            (results["risk_level"] == "High").sum()
        ),
        "moderate_customers": int(
            (results["risk_level"] == "Moderate").sum()
        ),
        "low_customers": int(
            (results["risk_level"] == "Low").sum()
        ),
        "total_positive_monthly_revenue": float(
            positive_revenue.sum()
        ),
        "estimated_monthly_revenue_at_risk": float(
            results[
                "estimated_monthly_revenue_at_risk"
            ].sum()
        ),
        "average_churn_probability": float(
            probabilities.mean()
        ),
        "negative_revenue_records": int(
            (revenue < 0).sum()
        )
    }

    with open(
        output_dir / "retention_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nRETENTION SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nTOP 10 CUSTOMERS BY ESTIMATED REVENUE EXPOSURE")

    print(
        results[
            [
                "priority_rank",
                "customer_record_id",
                "churn_probability",
                "risk_level",
                "estimated_monthly_revenue_at_risk"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nSaved results to:", output_dir)


def main():
    for dataset, config in CONFIG.items():
        try:
            process_dataset(dataset, config)

        except Exception as error:
            print(f"\nERROR processing {dataset}:")
            print(type(error).__name__, error)


if __name__ == "__main__":
    main()
