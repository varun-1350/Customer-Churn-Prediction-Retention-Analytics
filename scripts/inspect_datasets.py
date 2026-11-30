
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


DATASETS = {
    "IBM Telco": RAW_DIR / "Telco-Customer-Churn.csv",
    "Cell2Cell": RAW_DIR / "Cell2Cell-Customer-Churn.csv"
}


def inspect_dataset(name, path):

    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return

    df = pd.read_csv(path, low_memory=False)

    print("\n1. DATASET DIMENSIONS")
    print("-" * 40)
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. COLUMN NAMES")
    print("-" * 40)
    print(df.columns.tolist())

    print("\n3. DATA TYPES")
    print("-" * 40)
    print(df.dtypes.to_string())

    print("\n4. MISSING VALUES")
    print("-" * 40)

    missing = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    print(
        missing[missing["Missing_Count"] > 0]
        .sort_values(
            "Missing_Percentage",
            ascending=False
        ).to_string()
    )

    print("\n5. DUPLICATE RECORDS")
    print("-" * 40)
    print("Duplicate rows:", df.duplicated().sum())

    # Check likely customer identifier
    id_columns = [
        col for col in df.columns
        if "customer" in col.lower() and "id" in col.lower()
    ]

    for col in id_columns:
        print(
            f"Duplicate values in {col}:",
            df[col].duplicated().sum()
        )

    print("\n6. TARGET DISTRIBUTION")
    print("-" * 40)

    target_candidates = [
        col for col in df.columns
        if col.lower() in ["churn", "churn_value"]
    ]

    if target_candidates:

        target = target_candidates[0]

        print("Target column:", target)
        print(df[target].value_counts(dropna=False))

        print("\nTarget percentages:")
        print(
            (
                df[target].value_counts(normalize=True) * 100
            ).round(2)
        )

    else:
        print("Target column not detected.")

    print("\n7. NUMERICAL SUMMARY")
    print("-" * 40)
    print(
        df.describe(include="number").T.to_string()
    )

    print("\n8. CATEGORICAL SUMMARY")
    print("-" * 40)

    categorical = df.select_dtypes(
        include=["object", "category"]
    )

    for col in categorical.columns:

        print(f"\n{col}")
        print("Unique values:", df[col].nunique())
        print(df[col].value_counts(dropna=False).head(10))


if __name__ == "__main__":

    report_path = REPORT_DIR / "stage1_inspection.txt"

    with open(report_path, "w", encoding="utf-8") as report:

        import sys
        from contextlib import redirect_stdout

        with redirect_stdout(report):

            for name, path in DATASETS.items():
                inspect_dataset(name, path)

    print("[SUCCESS] Inspection completed.")
    print("Report saved to:", report_path)

    # Also display the report
    print("\n")
    print(report_path.read_text(encoding="utf-8"))
