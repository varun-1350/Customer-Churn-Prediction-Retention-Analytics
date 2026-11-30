
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def standardize_columns(df):

    df = df.copy()

    df.columns = [
        re.sub(
            r"_+",
            "_",
            re.sub(
                r"[^a-zA-Z0-9]+",
                "_",
                str(col).strip()
            )
        ).strip("_").lower()
        for col in df.columns
    ]

    return df


def clean_text_values(df):

    df = df.copy()

    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    return df


# --------------------------------------------------
# IBM TELCO CLEANING
# --------------------------------------------------

def clean_ibm():

    path = RAW_DIR / "Telco-Customer-Churn.csv"

    df = pd.read_csv(path)

    df = standardize_columns(df)
    df = clean_text_values(df)

    # Convert TotalCharges to numeric.
    df["totalcharges"] = pd.to_numeric(
        df["totalcharges"],
        errors="coerce"
    )

    # Investigate missing TotalCharges.
    missing_charges = df["totalcharges"].isna()

    zero_tenure = df["tenure"].eq(0)

    valid_zero_tenure = (
        missing_charges & zero_tenure
    )

    unresolved = (
        missing_charges & ~zero_tenure
    )

    print("\nIBM CLEANING")
    print("-" * 50)
    print("Missing TotalCharges:", missing_charges.sum())
    print("Missing with zero tenure:", valid_zero_tenure.sum())
    print("Unresolved missing charges:", unresolved.sum())

    # Fill only the structurally justified missing values.
    df.loc[valid_zero_tenure, "totalcharges"] = 0

    # Normalize categorical labels.
    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[col] = df[col].str.strip()

    # Preserve all records.
    output = PROCESSED_DIR / "ibm_telco_cleaned.csv"

    df.to_csv(output, index=False)

    print("Saved:", output)
    print("Final shape:", df.shape)


# --------------------------------------------------
# CELL2CELL CLEANING
# --------------------------------------------------

def clean_cell2cell():

    path = RAW_DIR / "Cell2Cell-Customer-Churn.csv"

    df = pd.read_csv(path, low_memory=False)

    df = standardize_columns(df)
    df = clean_text_values(df)
    

    # Normalize the target without assuming
    # the original target's encoding.
    if "churn" not in df.columns:
        raise ValueError(
            "Expected 'churn' target column not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Preserve missing targets for investigation.
    # Do not silently convert unknown labels to zero.
    target = df["churn"].astype("string").str.strip().str.lower()

    target_map = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0
    }

    normalized = target.map(target_map)

    unknown_labels = (
        target.notna() & normalized.isna()
    )

    if unknown_labels.any():
        print(
            "Unrecognized churn labels:",
            target[unknown_labels].unique().tolist()
        )

        raise ValueError(
            "Review Cell2Cell target labels before cleaning."
        )

    df["churn"] = normalized.astype("Int64")

    output = PROCESSED_DIR / "cell2cell_cleaned.csv"
    # Convert handset_price to numeric.
    # Values such as "Unknown" become NaN and are handled by the median imputer.
    df["handset_price"] = pd.to_numeric(
        df["handset_price"],
        errors="coerce"
    )
    df.to_csv(output, index=False)

    print("\nCELL2CELL CLEANING")
    print("-" * 50)
    print("Final shape:", df.shape)
    print("Missing target values:", df["churn"].isna().sum())
    print("Saved:", output)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    clean_ibm()
    clean_cell2cell()

    print("\nInitial cleaning completed.")
