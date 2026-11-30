
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"


FILES = [
    "ibm_telco_cleaned.csv",
    "cell2cell_cleaned.csv"
]


for filename in FILES:

    path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("Duplicate rows:", df.duplicated().sum())
    print("Missing cells:", df.isna().sum().sum())
    print("Memory usage (MB):",
          round(df.memory_usage(deep=True).sum() / 1024**2, 2))

    print("\nColumn types:")
    print(df.dtypes.value_counts())

    target = "churn"

    if target in df.columns:
        print("\nTarget distribution:")
        print(df[target].value_counts(dropna=False))
        print("\nTarget percentage:")
        print(
            df[target].value_counts(
                normalize=True,
                dropna=False
            ).mul(100).round(2)
        )

print("\nValidation completed.")
