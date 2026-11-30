
from pathlib import Path

import pandas as pd
import requests
from empulse.datasets import fetch_cell2cell

# Project root
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# DATASET 1: IBM TELCO CUSTOMER CHURN
# --------------------------------------------------

IBM_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

IBM_PATH = RAW_DIR / "Telco-Customer-Churn.csv"


def download_ibm():

    if IBM_PATH.exists():
        print("[SKIP] IBM dataset already exists.")
        return

    print("[DOWNLOAD] IBM Telco dataset...")

    response = requests.get(IBM_URL, timeout=60)
    response.raise_for_status()

    IBM_PATH.write_bytes(response.content)

    print("[SUCCESS] IBM dataset downloaded.")


# --------------------------------------------------
# DATASET 2: CELL2CELL CUSTOMER CHURN
# --------------------------------------------------

CELL2CELL_PATH = RAW_DIR / "Cell2Cell-Customer-Churn.csv"


def download_cell2cell():

    if CELL2CELL_PATH.exists():
        print("[SKIP] Cell2Cell dataset already exists.")
        return

    print("[DOWNLOAD] Cell2Cell dataset...")

    dataset = fetch_cell2cell(backend=pd)

    features = dataset.data.reset_index(drop=True)

    target = pd.Series(
        dataset.target,
        name="churn"
    ).reset_index(drop=True)

    df = pd.concat(
        [features, target],
        axis=1
    )

    df.to_csv(CELL2CELL_PATH, index=False)

    print("[SUCCESS] Cell2Cell dataset downloaded.")
    print("Records:", len(df))
    print("Columns:", len(df.columns))


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    download_ibm()
    download_cell2cell()

    print("\nAll dataset acquisition tasks completed.")
    print("Raw data location:", RAW_DIR)
