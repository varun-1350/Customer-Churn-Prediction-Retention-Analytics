
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Adjustable operational assumption:
# Maximum customers the retention team can contact per dataset.
CAMPAIGN_CAPACITY = {
    "ibm_telco": 1000,
    "cell2cell": 1000,
}

REVENUE_COLUMNS = {
    "ibm_telco": "monthlycharges",
    "cell2cell": "monthly_revenue",
}


def process_dataset(dataset: str) -> None:
    print(f"\n{'=' * 55}")
    print(f"CAMPAIGN PRIORITIZATION: {dataset.upper()}")
    print(f"{'=' * 55}")

    input_path = (
        PROJECT_ROOT
        / "reports"
        / "stage6"
        / dataset
        / "customer_risk_scores.csv"
    )

    output_dir = PROJECT_ROOT / "reports" / "stage7" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Missing input file: {input_path}")
        return

    df = pd.read_csv(input_path)

    required_columns = [
        "customer_record_id",
        "churn_probability",
        "risk_level",
        "estimated_monthly_revenue_at_risk",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        print(f"Missing required columns: {missing}")
        return

    df["churn_probability"] = pd.to_numeric(
        df["churn_probability"], errors="coerce"
    )

    df["estimated_monthly_revenue_at_risk"] = pd.to_numeric(
        df["estimated_monthly_revenue_at_risk"], errors="coerce"
    )

    # Check original revenue when available.
    revenue_column = REVENUE_COLUMNS[dataset]

    if revenue_column in df.columns:
        df[revenue_column] = pd.to_numeric(
            df[revenue_column], errors="coerce"
        )
        negative_revenue = df[revenue_column] < 0
    else:
        negative_revenue = pd.Series(False, index=df.index)

    invalid_exposure = (
        df["estimated_monthly_revenue_at_risk"].isna()
        | (df["estimated_monthly_revenue_at_risk"] < 0)
    )

    invalid_probability = (
        df["churn_probability"].isna()
        | ~df["churn_probability"].between(0, 1)
    )

    review_mask = (
        negative_revenue
        | invalid_exposure
        | invalid_probability
    )

    review_records = df.loc[review_mask].copy()
    candidates = df.loc[~review_mask].copy()

    # Only customers with positive estimated exposure are eligible.
    candidates = candidates[
        candidates["estimated_monthly_revenue_at_risk"] > 0
    ].copy()

    # Prioritize estimated monthly revenue exposure.
    candidates = candidates.sort_values(
        by=[
            "estimated_monthly_revenue_at_risk",
            "churn_probability",
        ],
        ascending=[False, False],
    ).reset_index(drop=True)

    capacity = CAMPAIGN_CAPACITY[dataset]
    selected = candidates.head(capacity).copy()

    selected["campaign_priority_rank"] = range(1, len(selected) + 1)

    # Divide selected customers into operational priority tiers.
    count = len(selected)
    tier_one_limit = max(1, round(count * 0.10)) if count else 0
    tier_two_limit = round(count * 0.40)

    selected["campaign_tier"] = "Priority 3"

    selected.loc[
        selected["campaign_priority_rank"] <= tier_two_limit,
        "campaign_tier",
    ] = "Priority 2"

    selected.loc[
        selected["campaign_priority_rank"] <= tier_one_limit,
        "campaign_tier",
    ] = "Priority 1"

    selected["selection_reason"] = (
        "Ranked by estimated monthly revenue exposure"
    )

    candidates["campaign_selected"] = False
    candidates.loc[: len(selected) - 1, "campaign_selected"] = True

    # Save outputs.
    selected.to_csv(
        output_dir / "campaign_priority_list.csv",
        index=False,
    )

    candidates.to_csv(
        output_dir / "campaign_candidate_pool.csv",
        index=False,
    )

    review_records.to_csv(
        output_dir / "campaign_review_records.csv",
        index=False,
    )

    selected_exposure = float(
        selected["estimated_monthly_revenue_at_risk"].sum()
    )

    total_eligible_exposure = float(
        candidates["estimated_monthly_revenue_at_risk"].sum()
    )

    summary = {
        "dataset": dataset,
        "total_customers_scored": int(len(df)),
        "records_requiring_data_review": int(len(review_records)),
        "eligible_customers": int(len(candidates)),
        "campaign_capacity": int(capacity),
        "customers_selected": int(len(selected)),
        "customers_not_selected": int(len(candidates) - len(selected)),
        "priority_1_customers": int(
            (selected["campaign_tier"] == "Priority 1").sum()
        ),
        "priority_2_customers": int(
            (selected["campaign_tier"] == "Priority 2").sum()
        ),
        "priority_3_customers": int(
            (selected["campaign_tier"] == "Priority 3").sum()
        ),
        "selected_estimated_monthly_revenue_exposure": round(
            selected_exposure, 2
        ),
        "total_eligible_estimated_monthly_revenue_exposure": round(
            total_eligible_exposure, 2
        ),
        "share_of_eligible_exposure_captured_percent": round(
            selected_exposure / total_eligible_exposure * 100, 2
        ) if total_eligible_exposure > 0 else 0,
    }

    with open(output_dir / "campaign_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\nCAMPAIGN SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nSaved results to: {output_dir}")


def main() -> None:
    for dataset in ["ibm_telco", "cell2cell"]:
        try:
            process_dataset(dataset)
        except Exception as error:
            print(f"ERROR processing {dataset}: {error}")


if __name__ == "__main__":
    main()
