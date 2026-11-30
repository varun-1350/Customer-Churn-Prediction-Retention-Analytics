from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "ibm_telco": {
        "path": ROOT / "data/processed/ibm_telco_cleaned.csv",
        "revenue_column": "monthlycharges",
        "numeric_features": [
            "tenure",
            "monthlycharges",
            "totalcharges",
        ],
        "categorical_features": [
            "contract",
            "paymentmethod",
            "internetservice",
            "phoneservice",
            "paperlessbilling",
            "seniorcitizen",
            "partner",
            "dependents",
            "techsupport",
            "onlinesecurity",
        ],
    },
    "cell2cell": {
        "path": ROOT / "data/processed/cell2cell_cleaned.csv",
        "revenue_column": "monthly_revenue",
        "numeric_features": [
            "months_in_service",
            "monthly_revenue",
            "monthly_minutes",
            "overage_minutes",
            "customer_care_calls",
            "dropped_calls",
            "unanswered_calls",
            "current_equipment_days",
            "age_hh1",
            "age_hh2",
        ],
        "categorical_features": [
            "credit_rating",
            "marital_status",
            "occupation",
            "prizm_code",
            "handset_refurbished",
            "handset_web_capable",
            "truck_owner",
            "homeownership",
            "has_credit_card",
            "made_call_to_retention_team",
        ],
    },
}


# --------------------------------------------------
# GENERAL SETTINGS
# --------------------------------------------------

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

OUTPUT_ROOT = ROOT / "reports/eda"
FIGURE_ROOT = ROOT / "reports/figures"


def normalize_target(series):
    """Convert supported churn labels into 0 and 1."""

    values = series.astype(str).str.strip().str.lower()

    mapping = {
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0,
    }

    result = values.map(mapping)

    if result.isna().any():
        unknown = values[result.isna()].unique().tolist()
        raise ValueError(f"Unknown churn labels: {unknown}")

    return result.astype(int)


def save_plot(fig, path):
    """Save and close a plot."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------
# ANALYSIS FUNCTIONS
# --------------------------------------------------

def churn_distribution(df, name, output_dir, figure_dir):
    counts = df["churn"].value_counts().sort_index()
    percentages = df["churn"].value_counts(normalize=True).sort_index() * 100

    summary = pd.DataFrame({
        "churn": counts.index,
        "customers": counts.values,
        "percentage": percentages.values,
    })

    summary["churn"] = summary["churn"].map({
        0: "Not Churned",
        1: "Churned",
    })

    summary.to_csv(output_dir / "churn_distribution.csv", index=False)

    fig, ax = plt.subplots()
    sns.barplot(
        data=summary,
        x="churn",
        y="customers",
        ax=ax,
    )
    ax.set_title(f"{name}: Customer Churn Distribution")
    ax.set_xlabel("Customer Status")
    ax.set_ylabel("Number of Customers")

    save_plot(fig, figure_dir / "01_churn_distribution.png")

    return summary


def numeric_analysis(df, config, name, output_dir, figure_dir):
    features = [
        col for col in config["numeric_features"]
        if col in df.columns
    ]

    if not features:
        return pd.DataFrame()

    stats = df[features].describe().T
    stats.to_csv(output_dir / "numeric_summary.csv")

    # Compare numeric feature distributions by churn status.
    for index, feature in enumerate(features, start=1):
        plot_data = df[[feature, "churn"]].dropna().copy()

        if plot_data.empty:
            continue

        plot_data["customer_status"] = plot_data["churn"].map({
            0: "Not Churned",
            1: "Churned",
        })

        fig, ax = plt.subplots()
        sns.boxplot(
            data=plot_data,
            x="customer_status",
            y=feature,
            ax=ax,
        )
        ax.set_title(f"{name}: {feature} by Churn Status")
        ax.set_xlabel("Customer Status")
        ax.set_ylabel(feature.replace("_", " ").title())

        save_plot(
            fig,
            figure_dir / f"numeric_{index}_{feature}.png",
        )

    # Correlation heatmap.
    numeric_df = df[features + ["churn"]].select_dtypes(
        include=np.number
    )

    if numeric_df.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax,
        )
        ax.set_title(f"{name}: Numeric Feature Correlations")

        save_plot(fig, figure_dir / "numeric_correlation.png")

    return stats


def categorical_analysis(df, config, name, output_dir, figure_dir):
    features = [
        col for col in config["categorical_features"]
        if col in df.columns
    ]

    all_results = []

    for index, feature in enumerate(features, start=1):
        temp = df[[feature, "churn"]].copy()
        temp[feature] = temp[feature].fillna("Unknown")

        result = (
            temp.groupby(feature, dropna=False)
            .agg(
                customers=("churn", "size"),
                churn_rate=("churn", "mean"),
            )
            .reset_index()
        )

        result["churn_rate"] *= 100
        result.insert(0, "feature", feature)
        result = result.rename(columns={feature: "category"})

        all_results.append(result)

        # Avoid unstable conclusions from very small groups.
        plot_data = result[result["customers"] >= 30].copy()

        if plot_data.empty:
            continue

        plot_data = plot_data.sort_values(
            "churn_rate",
            ascending=False,
        ).head(12)

        fig, ax = plt.subplots(figsize=(11, 6))
        sns.barplot(
            data=plot_data,
            x="churn_rate",
            y="category",
            ax=ax,
        )

        ax.set_title(f"{name}: Churn Rate by {feature}")
        ax.set_xlabel("Churn Rate (%)")
        ax.set_ylabel(feature.replace("_", " ").title())

        save_plot(
            fig,
            figure_dir / f"categorical_{index}_{feature}.png",
        )

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(
            output_dir / "categorical_churn_rates.csv",
            index=False,
        )
        return combined

    return pd.DataFrame()


# --------------------------------------------------
# MAIN DATASET PIPELINE
# --------------------------------------------------

def run_dataset(name, config):
    print(f"\n{'=' * 55}")
    print(f"Running EDA: {name}")
    print(f"{'=' * 55}")

    data_path = config["path"]

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    output_dir = OUTPUT_ROOT / name
    figure_dir = FIGURE_ROOT / name

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    if "churn" not in df.columns:
        raise ValueError(f"'churn' column missing in {name}")

    df["churn"] = normalize_target(df["churn"])

    # 1. Basic dataset information.
    missing = (
        df.isna()
        .sum()
        .reset_index()
    )
    missing.columns = ["column", "missing_count"]
    missing["missing_percentage"] = (
        missing["missing_count"] / len(df) * 100
    )
    missing = missing[missing["missing_count"] > 0]
    missing.to_csv(output_dir / "missing_values.csv", index=False)

    # 2. Churn distribution.
    distribution = churn_distribution(
        df, name, output_dir, figure_dir
    )

    # 3. Numeric analysis.
    numeric_analysis(
        df, config, name, output_dir, figure_dir
    )

    # 4. Categorical analysis.
    categorical = categorical_analysis(
        df, config, name, output_dir, figure_dir
    )

    # 5. Descriptive revenue exposure.
    revenue_col = config["revenue_column"]

    if revenue_col in df.columns:
        churned = df[df["churn"] == 1]
        revenue_value = churned[revenue_col].sum()

        revenue_summary = pd.DataFrame([{
            "revenue_column": revenue_col,
            "churned_customer_count": len(churned),
            "sum_for_churned_customers": revenue_value,
            "mean_for_churned_customers": churned[
                revenue_col
            ].mean(),
        }])

        revenue_summary.to_csv(
            output_dir / "churned_customer_revenue_summary.csv",
            index=False,
        )

    # 6. Text report.
    churn_rate = df["churn"].mean() * 100

    report = [
        f"EDA REPORT: {name}",
        "=" * 50,
        f"Total customers: {len(df):,}",
        f"Total features: {df.shape[1]}",
        f"Churned customers: {(df['churn'] == 1).sum():,}",
        f"Non-churned customers: {(df['churn'] == 0).sum():,}",
        f"Overall churn rate: {churn_rate:.2f}%",
        f"Missing cells: {df.isna().sum().sum():,}",
    ]

    (output_dir / "eda_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n".join(report))
    print(f"\nOutputs saved to: {output_dir}")
    print(f"Charts saved to: {figure_dir}")


def main():
    for name, config in DATASETS.items():
        run_dataset(name, config)

    print("\nEDA completed for both datasets.")


if __name__ == "__main__":
    main()