
from pathlib import Path

import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data/processed/stage4"
MODEL_ROOT = ROOT / "reports/stage5"
OUTPUT_ROOT = ROOT / "reports/stage5"

RANDOM_STATE = 42
BACKGROUND_SIZE = 100
EXPLAIN_SIZE = 300

# Explain selected models rather than running expensive explanations
# for every model.
SELECTED_MODELS = {
    "ibm_telco": [
        "logistic_regression",
        "random_forest"
    ],
    "cell2cell": [
        "random_forest",
        "xgboost"
    ]
}


def to_dense(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray()

    return np.asarray(matrix)


def load_feature_names(dataset, number_of_features):
    preprocessor_path = (
        DATA_ROOT / dataset / "preprocessor.joblib"
    )

    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)

        try:
            names = preprocessor.get_feature_names_out()

            if len(names) == number_of_features:
                return np.asarray(names, dtype=str)

        except Exception as error:
            print("Could not extract feature names:", error)

    print("Using fallback feature names.")

    return np.array([
        f"feature_{i}"
        for i in range(number_of_features)
    ])


def load_data(dataset):
    folder = DATA_ROOT / dataset

    X_train = load_npz(folder / "X_train.npz")
    X_test = load_npz(folder / "X_test.npz")

    return X_train, X_test


def get_positive_class_shap_values(raw_values):
    # Older SHAP versions may return one array per class.
    if isinstance(raw_values, list):
        raw_values = raw_values[1]

    values = np.asarray(raw_values)

    # Newer versions may return:
    # samples x features x classes
    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.shape[0] == 2:
            values = values[1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


def get_positive_class_base_value(explainer):
    base = np.asarray(explainer.expected_value)

    if base.ndim == 0:
        return float(base)

    if base.size == 2:
        return float(base.reshape(-1)[1])

    return float(base.reshape(-1)[0])


def create_plots(
    values,
    X_explain,
    feature_names,
    output_dir,
    model_name
):
    # Global importance bar plot
    plt.figure()

    shap.summary_plot(
        values,
        X_explain,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False
    )

    plt.title(f"{model_name} - Global SHAP Importance")
    plt.tight_layout()

    plt.savefig(
        output_dir / "global_feature_importance.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close("all")

    # SHAP beeswarm plot
    plt.figure()

    shap.summary_plot(
        values,
        X_explain,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

    plt.title(f"{model_name} - SHAP Summary")
    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close("all")


def explain_model(dataset, model_name):
    print(f"\nExplaining {dataset} / {model_name}")

    data_dir = DATA_ROOT / dataset

    model_path = (
        MODEL_ROOT
        / dataset
        / "threshold_analysis"
        / f"{model_name}_final.joblib"
    )

    if not model_path.exists():
        print("Model file missing:", model_path)
        return

    X_train, X_test = load_data(dataset)

    rng = np.random.default_rng(RANDOM_STATE)

    background_count = min(
        BACKGROUND_SIZE,
        X_train.shape[0]
    )

    explain_count = min(
        EXPLAIN_SIZE,
        X_test.shape[0]
    )

    background_indices = rng.choice(
        X_train.shape[0],
        size=background_count,
        replace=False
    )

    explain_indices = rng.choice(
        X_test.shape[0],
        size=explain_count,
        replace=False
    )

    background = to_dense(
        X_train[background_indices]
    )

    X_explain = to_dense(
        X_test[explain_indices]
    )

    model = joblib.load(model_path)

    feature_names = load_feature_names(
        dataset,
        X_explain.shape[1]
    )

    if model_name == "logistic_regression":
        explainer = shap.LinearExplainer(
            model,
            background
        )
    else:
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional"
        )

    raw_values = explainer.shap_values(X_explain)

    shap_values = get_positive_class_shap_values(
        raw_values
    )

    if shap_values.shape != X_explain.shape:
        raise ValueError(
            f"SHAP shape {shap_values.shape} does not match "
            f"input shape {X_explain.shape}"
        )

    base_value = get_positive_class_base_value(
        explainer
    )

    output_dir = (
        OUTPUT_ROOT
        / dataset
        / "shap_analysis"
        / model_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Global feature importance
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.abs(
            shap_values
        ).mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        output_dir / "feature_importance.csv",
        index=False
    )

    # Save visual explanations
    create_plots(
        shap_values,
        X_explain,
        feature_names,
        output_dir,
        model_name
    )

    # Explain the highest predicted-risk customer in the
    # explanation sample. This is an illustrative test customer,
    # not a claim about a real person's identity.
    probabilities = model.predict_proba(
        X_explain
    )[:, 1]

    highest_risk_index = int(
        np.argmax(probabilities)
    )

    local_values = shap_values[
        highest_risk_index
    ]

    local_explanation = pd.DataFrame({
        "feature": feature_names,
        "feature_value": X_explain[
            highest_risk_index
        ],
        "shap_value": local_values
    })

    local_explanation["absolute_shap"] = (
        local_explanation["shap_value"].abs()
    )

    local_explanation = local_explanation.sort_values(
        "absolute_shap",
        ascending=False
    )

    local_explanation.to_csv(
        output_dir / "highest_risk_customer_explanation.csv",
        index=False
    )

    # Waterfall plot for the highest-risk test observation
    explanation = shap.Explanation(
        values=local_values,
        base_values=base_value,
        data=X_explain[highest_risk_index],
        feature_names=feature_names
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.gcf().savefig(
        output_dir / "highest_risk_customer_waterfall.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close("all")

    print("\nTop 10 influential features:")

    print(
        importance.head(10).to_string(index=False)
    )

    print(
        "\nHighest-risk sample probability:",
        round(
            float(probabilities[highest_risk_index]),
            4
        )
    )

    print("Saved explanations to:", output_dir)


def main():
    for dataset, models in SELECTED_MODELS.items():
        for model_name in models:
            try:
                explain_model(dataset, model_name)

            except Exception as error:
                print(
                    f"\nERROR: {dataset} / {model_name}"
                )
                print(type(error).__name__, error)


if __name__ == "__main__":
    main()
