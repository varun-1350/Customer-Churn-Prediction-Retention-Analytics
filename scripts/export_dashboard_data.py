
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "dashboard" / "data"

DATASETS = {
    "ibm_telco": {
        "label": "IBM Telco",
        "target": "churn",
        "cleaned_file": "ibm_telco_cleaned.csv",
    },
    "cell2cell": {
        "label": "Cell2Cell",
        "target": "churn",
        "cleaned_file": "cell2cell_cleaned.csv",
    },
}


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def process_dataset(dataset: str, config: dict) -> None:
    print(f"\nPreparing dashboard data: {config['label']}")

    stage6 = ROOT / "reports" / "stage6" / dataset
    stage7 = ROOT / "reports" / "stage7" / dataset
    stage8 = ROOT / "reports" / "stage8" / dataset

    risk = pd.read_csv(stage6 / "customer_risk_scores.csv")
    campaign = pd.read_csv(stage7 / "campaign_priority_list.csv")
    cleaned = pd.read_csv(
        ROOT / "data" / "processed" / config["cleaned_file"]
    )
    scenarios = pd.read_csv(
        stage8 / "campaign_scenario_comparison.csv"
    )

    retention_summary = read_json(
        stage6 / "retention_summary.json"
    )
    campaign_summary = read_json(
        stage7 / "campaign_summary.json"
    )

    target = config["target"]

    if target not in cleaned.columns:
        raise ValueError(
            f"Target column '{target}' missing from cleaned dataset"
        )

    actual_churn = (
        cleaned[target]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["yes", "1", "true"])
    )

    churn_count = int(actual_churn.sum())
    total_count = int(len(cleaned))

    risk_distribution = (
        risk.groupby("risk_level")
        .agg(
            customers=("customer_record_id", "count"),
            estimated_exposure=(
                "estimated_monthly_revenue_at_risk", "sum"
            ),
        )
        .reset_index()
    )

    tier_distribution = (
        campaign.groupby("campaign_tier")
        .agg(
            customers=("customer_record_id", "count"),
            estimated_exposure=(
                "estimated_monthly_revenue_at_risk", "sum"
            ),
        )
        .reset_index()
    )

    campaign_columns = [
        "campaign_priority_rank",
        "customer_record_id",
        "churn_probability",
        "risk_level",
        "campaign_tier",
        "estimated_monthly_revenue_at_risk",
    ]

    campaign_columns = [
        col for col in campaign_columns if col in campaign.columns
    ]

    campaign_table = (
        campaign[campaign_columns]
        .sort_values("campaign_priority_rank")
        .head(100)
        .copy()
    )

    payload = {
        "dataset": dataset,
        "label": config["label"],
        "kpis": {
            "total_customers": total_count,
            "actual_churned_customers": churn_count,
            "actual_churn_rate_percent": round(
                churn_count / total_count * 100, 2
            ) if total_count else 0,
            "average_churn_probability": round(
                float(retention_summary["average_churn_probability"]),
                4,
            ),
            "estimated_monthly_revenue_at_risk": round(
                float(
                    retention_summary[
                        "estimated_monthly_revenue_at_risk"
                    ]
                ),
                2,
            ),
            "customers_requiring_attention": int(
                retention_summary["customers_requiring_attention"]
            ),
            "campaign_customers_selected": int(
                campaign_summary["customers_selected"]
            ),
            "campaign_exposure_captured_percent": float(
                campaign_summary[
                    "share_of_eligible_exposure_captured_percent"
                ]
            ),
            "records_requiring_review": int(
                campaign_summary["records_requiring_data_review"]
            ),
        },
        "risk_distribution": risk_distribution.to_dict("records"),
        "tier_distribution": tier_distribution.to_dict("records"),
        "scenarios": scenarios.to_dict("records"),
        "campaign_customers": campaign_table.to_dict("records"),
        "notes": {
            "revenue": (
                "Monetary values use the original dataset's currency "
                "units. No currency conversion is assumed."
            ),
            "simulation": (
                "Campaign outcomes are hypothetical scenario estimates, "
                "not observed campaign results."
            ),
            "churn_rate": (
                "Actual churn rate is calculated from the dataset target."
            ),
        },
    }

    output_path = OUTPUT_DIR / f"{dataset}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)

    print(f"Customers: {total_count}")
    print(f"Actual churn rate: {payload['kpis']['actual_churn_rate_percent']}%")
    print(f"Campaign selected: {payload['kpis']['campaign_customers_selected']}")
    print(f"Exported: {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset, config in DATASETS.items():
        try:
            process_dataset(dataset, config)
        except Exception as error:
            print(f"ERROR processing {dataset}: {error}")


if __name__ == "__main__":
    main()
