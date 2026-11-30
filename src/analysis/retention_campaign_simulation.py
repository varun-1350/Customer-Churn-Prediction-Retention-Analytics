
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Illustrative assumptions. Replace these with actual campaign costs
# and measured retention results when available.
CONTACT_COST_PER_CUSTOMER = 1.0
OFFER_COST_PER_REDEMPTION = 10.0

SCENARIOS = {
    "Conservative": {
        "retention_success_rate": 0.05,
        "offer_redemption_rate": 0.50,
    },
    "Base": {
        "retention_success_rate": 0.10,
        "offer_redemption_rate": 0.60,
    },
    "Optimistic": {
        "retention_success_rate": 0.15,
        "offer_redemption_rate": 0.70,
    },
}


def simulate_dataset(dataset: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"RETENTION CAMPAIGN SIMULATION: {dataset.upper()}")
    print(f"{'=' * 60}")

    input_path = (
        PROJECT_ROOT
        / "reports"
        / "stage7"
        / dataset
        / "campaign_priority_list.csv"
    )

    output_dir = PROJECT_ROOT / "reports" / "stage8" / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Missing campaign list: {input_path}")
        return

    df = pd.read_csv(input_path)

    required_columns = [
        "customer_record_id",
        "estimated_monthly_revenue_at_risk",
        "campaign_tier",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        print(f"Missing required columns: {missing}")
        return

    df["estimated_monthly_revenue_at_risk"] = pd.to_numeric(
        df["estimated_monthly_revenue_at_risk"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["estimated_monthly_revenue_at_risk"]
    ).copy()

    df = df[
        df["estimated_monthly_revenue_at_risk"] >= 0
    ].copy()

    customer_count = len(df)

    if customer_count == 0:
        print("No eligible campaign customers found.")
        return

    total_exposure = float(
        df["estimated_monthly_revenue_at_risk"].sum()
    )

    contact_cost = (
        customer_count * CONTACT_COST_PER_CUSTOMER
    )

    results = []

    for scenario_name, assumptions in SCENARIOS.items():
        success_rate = assumptions["retention_success_rate"]
        redemption_rate = assumptions["offer_redemption_rate"]

        # Expected monthly revenue retained under the scenario.
        expected_retained_revenue = total_exposure * success_rate

        # Expected number of customers redeeming the offer.
        expected_redemptions = customer_count * redemption_rate

        offer_cost = (
            expected_redemptions * OFFER_COST_PER_REDEMPTION
        )

        total_campaign_cost = contact_cost + offer_cost

        net_monthly_benefit = (
            expected_retained_revenue - total_campaign_cost
        )

        roi = (
            net_monthly_benefit / total_campaign_cost
            if total_campaign_cost > 0
            else 0
        )

        break_even_success_rate = (
            total_campaign_cost / total_exposure * 100
            if total_exposure > 0
            else None
        )

        results.append({
            "dataset": dataset,
            "scenario": scenario_name,
            "customers_contacted": customer_count,
            "estimated_monthly_exposure": round(
                total_exposure, 2
            ),
            "retention_success_rate_percent": round(
                success_rate * 100, 2
            ),
            "offer_redemption_rate_percent": round(
                redemption_rate * 100, 2
            ),
            "expected_successful_retention_equivalents": round(
                customer_count * success_rate, 2
            ),
            "expected_retained_monthly_revenue": round(
                expected_retained_revenue, 2
            ),
            "contact_cost": round(contact_cost, 2),
            "expected_offer_cost": round(offer_cost, 2),
            "total_campaign_cost": round(
                total_campaign_cost, 2
            ),
            "net_monthly_benefit": round(
                net_monthly_benefit, 2
            ),
            "roi_percent": round(roi * 100, 2),
            "break_even_retention_success_rate_percent": round(
                break_even_success_rate, 2
            ) if break_even_success_rate is not None else None,
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "campaign_scenario_comparison.csv",
        index=False,
    )

    # Also generate a customer-level exposure and tier summary.
    tier_summary = (
        df.groupby("campaign_tier", dropna=False)
        .agg(
            customers=("customer_record_id", "count"),
            estimated_monthly_exposure=(
                "estimated_monthly_revenue_at_risk", "sum"
            ),
        )
        .reset_index()
    )

    tier_summary["estimated_monthly_exposure"] = (
        tier_summary["estimated_monthly_exposure"].round(2)
    )

    tier_summary.to_csv(
        output_dir / "campaign_tier_summary.csv",
        index=False,
    )

    assumptions = {
        "dataset": dataset,
        "currency_note": (
            "All monetary values use the source dataset's "
            "currency units; currency is not assumed."
        ),
        "simulation_period": "One month of estimated retained revenue",
        "contact_cost_per_customer": CONTACT_COST_PER_CUSTOMER,
        "offer_cost_per_redemption": OFFER_COST_PER_REDEMPTION,
        "scenarios": SCENARIOS,
        "warning": (
            "Hypothetical simulation only. Retention success rates, "
            "offer redemption rates and costs are assumptions, "
            "not observed campaign outcomes."
        ),
    }

    with open(
        output_dir / "simulation_assumptions.json", "w"
    ) as file:
        json.dump(assumptions, file, indent=4)

    print("\nSCENARIO COMPARISON")
    print(
        results_df[
            [
                "scenario",
                "expected_retained_monthly_revenue",
                "total_campaign_cost",
                "net_monthly_benefit",
                "roi_percent",
                "break_even_retention_success_rate_percent",
            ]
        ].to_string(index=False)
    )

    print(f"\nCustomers simulated: {customer_count}")
    print(f"Estimated monthly exposure: {total_exposure:.2f}")
    print(f"Saved results to: {output_dir}")


def main() -> None:
    for dataset in ["ibm_telco", "cell2cell"]:
        try:
            simulate_dataset(dataset)
        except Exception as error:
            print(f"ERROR processing {dataset}: {error}")


if __name__ == "__main__":
    main()
