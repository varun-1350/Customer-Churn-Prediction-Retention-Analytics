
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

DATASETS = {
    "ibm_telco": RAW_DIR / "Telco-Customer-Churn.csv",
    "cell2cell": RAW_DIR / "Cell2Cell-Customer-Churn.csv"
}


def load_dataset(path):

    df = pd.read_csv(path, low_memory=False)

    # Standardize column names without changing original data.
    df.columns = (
        df.columns.astype(str)
        .str.strip()
    )

    # Treat whitespace-only strings as missing.
    df = df.replace(r"^\s*$", np.nan, regex=True)

    return df


def audit_dataset(name, path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = load_dataset(path)

    print(f"\nAUDITING: {name}")
    print("=" * 60)

    # 1. Structural information
    shape = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1])
    }

    # 2. Missing values
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    missing = missing[
        missing["missing_count"] > 0
    ].sort_values(
        "missing_percentage",
        ascending=False
    )

    # 3. Duplicates
    duplicate_rows = int(df.duplicated().sum())

    duplicate_columns = {}

    for col in df.columns:

        if (
            "id" in col.lower()
            or col.lower() in ["customerid", "customer_id"]
        ):
            duplicate_columns[col] = int(
                df[col].duplicated().sum()
            )

    # 4. Data types
    data_types = {
        col: str(dtype)
        for col, dtype in df.dtypes.items()
    }

    # 5. Cardinality
    cardinality = {
        col: int(df[col].nunique(dropna=True))
        for col in df.columns
    }

    # 6. Numerical statistics
    numerical = df.select_dtypes(
        include=np.number
    )

    numeric_summary = {}

    for col in numerical.columns:

        series = numerical[col].dropna()

        if len(series) == 0:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        numeric_summary[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "iqr_lower_bound": float(q1 - 1.5 * iqr),
            "iqr_upper_bound": float(q3 + 1.5 * iqr)
        }

    # 7. Target inspection
    target_candidates = [
        col for col in df.columns
        if col.lower() in ["churn", "churn_value"]
    ]

    target_summary = {}

    for target in target_candidates:

        counts = df[target].value_counts(
            dropna=False
        )

        percentages = df[target].value_counts(
            normalize=True,
            dropna=False
        ) * 100

        target_summary[target] = {
            "counts": {
                str(k): int(v)
                for k, v in counts.items()
            },
            "percentages": {
                str(k): round(float(v), 2)
                for k, v in percentages.items()
            }
        }

    # 8. Categorical values
    categorical = df.select_dtypes(
        include=["object", "category"]
    )

    category_summary = {}

    for col in categorical.columns:

        counts = df[col].value_counts(
            dropna=False
        )

        category_summary[col] = {
            str(k): int(v)
            for k, v in counts.head(30).items()
        }

    # 9. Build report
    report = {
        "dataset": name,
        "shape": shape,
        "missing_values": missing.to_dict(
            orient="index"
        ),
        "duplicate_rows": duplicate_rows,
        "duplicate_identifiers": duplicate_columns,
        "data_types": data_types,
        "cardinality": cardinality,
        "numeric_summary": numeric_summary,
        "target_summary": target_summary,
        "categorical_summary": category_summary
    }

    output_path = REPORT_DIR / f"{name}_quality_audit.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=4,
            allow_nan=False
        )

    # Also export missing-value table.
    missing.to_csv(
        REPORT_DIR / f"{name}_missing_values.csv"
    )

    print("Shape:", shape)
    print("Duplicate rows:", duplicate_rows)
    print("Columns with missing values:", len(missing))
    print("Audit saved:", output_path)

    return report


if __name__ == "__main__":

    for name, path in DATASETS.items():
        audit_dataset(name, path)

    print("\nAll quality audits completed.")
