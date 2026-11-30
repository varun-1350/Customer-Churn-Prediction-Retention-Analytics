
from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "ibm_telco": {
        "path": ROOT / "data/processed/ibm_telco_cleaned.csv",
        "target": "churn",
        "exclude": ["customerid"]
    },
    "cell2cell": {
        "path": ROOT / "data/processed/cell2cell_cleaned.csv",
        "target": "churn",
        "exclude": []
    }
}

OUTPUT = ROOT / "reports/stage4"


def cramers_v(table):
    chi2, _, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    r, k = table.shape

    if n == 0 or min(r - 1, k - 1) <= 0:
        return np.nan

    return np.sqrt(
        chi2 / (n * min(r - 1, k - 1))
    )


def rank_biserial(x, y):
    result = mannwhitneyu(
        x, y, alternative="two-sided"
    )

    # Positive means the first group tends to
    # have larger values than the second group.
    return 2 * result.statistic / (len(x) * len(y)) - 1


def analyse_dataset(name, config):
    df = pd.read_csv(config["path"])
    target = config["target"]

    df[target] = (
        df[target].astype(str).str.strip().str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0,
              "true": 1, "false": 0})
    )

    df = df.dropna(subset=[target])
    y = df[target].astype(int)

    categorical_results = []
    numeric_results = []

    excluded = set(config["exclude"] + [target])

    for col in df.columns:
        if col in excluded:
            continue

        series = df[col]

        if series.isna().all():
            continue

        if (
            pd.api.types.is_numeric_dtype(series)
            and series.nunique(dropna=True) > 10
        ):
            temp = pd.DataFrame({
                "feature": series,
                "target": y
            }).dropna()

            churned = temp.loc[
                temp["target"] == 1, "feature"
            ]

            retained = temp.loc[
                temp["target"] == 0, "feature"
            ]

            if len(churned) == 0 or len(retained) == 0:
                continue

            test = mannwhitneyu(
                churned, retained,
                alternative="two-sided"
            )

            numeric_results.append({
                "feature": col,
                "churned_median": churned.median(),
                "retained_median": retained.median(),
                "u_statistic": test.statistic,
                "p_value": test.pvalue,
                "rank_biserial": rank_biserial(
                    churned, retained
                ),
                "sample_churned": len(churned),
                "sample_retained": len(retained)
            })

        else:
            temp = pd.DataFrame({
                "feature": series.fillna("__MISSING__").astype(str),
                "target": y
            })

            table = pd.crosstab(
                temp["feature"], temp["target"]
            )

            if table.shape[0] < 2 or table.shape[1] < 2:
                continue

            chi2, p, dof, expected = chi2_contingency(
                table, correction=False
            )

            categorical_results.append({
                "feature": col,
                "chi2": chi2,
                "degrees_of_freedom": dof,
                "p_value": p,
                "cramers_v": cramers_v(table),
                "min_expected_frequency": expected.min(),
                "expected_below_5_pct": (
                    (expected < 5).mean() * 100
                )
            })

    for results in [
        categorical_results, numeric_results
    ]:
        if results:
            adjusted = multipletests(
                [r["p_value"] for r in results],
                method="fdr_bh"
            )[1]

            for row, value in zip(results, adjusted):
                row["adjusted_p_value"] = value
                row["significant_fdr_5pct"] = bool(
                    value < 0.05
                )

    out = OUTPUT / name
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(categorical_results).to_csv(
        out / "categorical_statistical_tests.csv",
        index=False
    )

    pd.DataFrame(numeric_results).to_csv(
        out / "numeric_statistical_tests.csv",
        index=False
    )

    summary = {
        "dataset": name,
        "rows_analysed": len(df),
        "churn_rate": float(y.mean()),
        "categorical_tests": len(categorical_results),
        "numeric_tests": len(numeric_results),
        "categorical_significant": sum(
            r["significant_fdr_5pct"]
            for r in categorical_results
        ),
        "numeric_significant": sum(
            r["significant_fdr_5pct"]
            for r in numeric_results
        )
    }

    with open(out / "statistical_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print(f"\nCompleted: {name}")
    print(json.dumps(summary, indent=4))


def main():
    for name, config in DATASETS.items():
        analyse_dataset(name, config)


if __name__ == "__main__":
    main()
