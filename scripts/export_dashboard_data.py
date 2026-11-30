
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "dashboard" / "public_data"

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


def records_without_private_fields(
    frame: pd.DataFrame,
    allowed_columns: list[str],
) -> list[dict]:
    """Export only explicitly approved aggregate fields."""
    available = [col for col in allowed_columns if col in frame.columns]
    return frame[available].to_dict("records")


def process_dataset(dataset: str, config: dict) -> None:
    print(f"\nPreparing public dashboard data: {config['label']}")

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

    retention_summary = read_json(stage6 / "retention_summary.json")
    campaign_summary = read_json(stage7 / "campaign_summary.json")

    target = config["target"]
    if target not in cleaned.columns:
        raise ValueError(f"Target column '{target}' missing")

    actual_churn = (
        cleaned[target]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["yes", "1", "true"])
    )

    total_count = int(len(cleaned))
    churn_count = int(actual_churn.sum())

    risk_distribution = (
        risk.groupby("risk_level")
        .agg(
            customers=("risk_level", "size"),
            estimated_exposure=(
                "estimated_monthly_revenue_at_risk", "sum"
            ),
        )
        .reset_index()
    )

    tier_distribution = (
        campaign.groupby("campaign_tier")
        .agg(
            customers=("campaign_tier", "size"),
            estimated_exposure=(
                "estimated_monthly_revenue_at_risk", "sum"
            ),
        )
        .reset_index()
    )

    # Explicit allowlists prevent customer-level columns from being exported.
    risk_records = records_without_private_fields(
        risk_distribution,
        ["risk_level", "customers", "estimated_exposure"],
    )

    tier_records = records_without_private_fields(
        tier_distribution,
        ["campaign_tier", "customers", "estimated_exposure"],
    )

    scenario_records = records_without_private_fields(
        scenarios,
        [
            "scenario",
            "net_monthly_benefit",
            "expected_retained_monthly_revenue",
        ],
    )

    if not scenario_records:
        raise ValueError("No approved scenario fields found")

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
                float(retention_summary["average_churn_probability"]), 4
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
        "risk_distribution": risk_records,
        "tier_distribution": tier_records,
        "scenarios": scenario_records,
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
            "privacy": (
                "This public dashboard contains aggregate statistics only. "
                "No customer IDs or individual model scores are exported."
            ),
        },
    }

    output_path = OUTPUT_DIR / f"{dataset}.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)

    print(f"Customers analysed: {total_count}")
    print(
        "Actual churn rate: "
        f"{payload['kpis']['actual_churn_rate_percent']}%"
    )
    print(
        "Campaign customers selected: "
        f"{payload['kpis']['campaign_customers_selected']}"
    )
    print(f"Public export created: {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset, config in DATASETS.items():
        try:
            process_dataset(dataset, config)
        except Exception as error:
            print(f"ERROR processing {dataset}: {error}")


if __name__ == "__main__":
    main()
