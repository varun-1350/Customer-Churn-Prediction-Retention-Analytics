
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    brier_score_loss
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = ROOT / "data/processed/stage4"
MODEL_ROOT = ROOT / "models"
OUTPUT_ROOT = ROOT / "reports/stage5"

RANDOM_STATE = 42


def load_data(name):
    folder = DATA_ROOT / name

    X_train = load_npz(folder / "X_train.npz")
    X_test = load_npz(folder / "X_test.npz")

    y_train = pd.read_csv(
        folder / "y_train.csv"
    ).iloc[:, 0].to_numpy()

    y_test = pd.read_csv(
        folder / "y_test.csv"
    ).iloc[:, 0].to_numpy()

    return X_train, X_test, y_train, y_test


def get_models():
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )

    except ImportError:
        print("XGBoost unavailable. Skipping.")

    return models


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "f2": fbeta_score(
            y_true, predictions, beta=2,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "brier_score": brier_score_loss(
            y_true, probabilities
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


def select_threshold(y_true, oof_probabilities):
    candidates = np.linspace(0.05, 0.95, 181)

    results = []

    for threshold in candidates:
        metrics = calculate_metrics(
            y_true, oof_probabilities, threshold
        )

        results.append(metrics)

    table = pd.DataFrame(results)

    # Maximise F2 using training-only out-of-fold predictions.
    best = table.sort_values(
        ["f2", "precision"],
        ascending=[False, False]
    ).iloc[0]

    return float(best["threshold"]), table


def save_evaluation_plots(
    name, model_name, y_test, probabilities,
    threshold, output_dir
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions,
        display_labels=["Retained", "Churned"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title(
        f"{name} - {model_name} - Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{model_name}_confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    # Precision-recall curve
    precision, recall, _ = precision_recall_curve(
        y_test, probabilities
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        f"{name} - {model_name} - Precision Recall"
    )
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{model_name}_pr_curve.png",
        dpi=150
    )

    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(
        y_test, probabilities
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"{name} - {model_name} - ROC Curve"
    )
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{model_name}_roc_curve.png",
        dpi=150
    )

    plt.close(fig)

    # Calibration / reliability diagram
    from sklearn.calibration import calibration_curve

    observed, predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(predicted, observed, marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title(
        f"{name} - {model_name} - Calibration"
    )
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{model_name}_calibration.png",
        dpi=150
    )

    plt.close(fig)


def process_dataset(name):
    print(f"\n{'=' * 55}")
    print(f"THRESHOLD OPTIMISATION: {name.upper()}")
    print(f"{'=' * 55}")

    X_train, X_test, y_train, y_test = load_data(name)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = get_models()

    output_dir = OUTPUT_ROOT / name / "threshold_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []

    for model_name, model in models.items():
        print(f"\nProcessing {model_name}...")

        # Generate out-of-fold probabilities using training data only.
        oof_probabilities = cross_val_predict(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        best_threshold, threshold_table = select_threshold(
            y_train,
            oof_probabilities
        )

        threshold_table.to_csv(
            output_dir / f"{model_name}_threshold_search.csv",
            index=False
        )

        # Train final model using all training observations.
        final_model = clone(model)
        final_model.fit(X_train, y_train)

        test_probabilities = final_model.predict_proba(
            X_test
        )[:, 1]

        baseline_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            0.5
        )

        optimised_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            best_threshold
        )

        result = {
            "model": model_name,
            "selected_threshold": best_threshold,
            "baseline_0.5": baseline_metrics,
            "optimised": optimised_metrics
        }

        summary.append(result)

        joblib.dump(
            final_model,
            output_dir / f"{model_name}_final.joblib"
        )

        save_evaluation_plots(
            name,
            model_name,
            y_test,
            test_probabilities,
            best_threshold,
            output_dir
        )

        print(
            f"Selected threshold: {best_threshold:.3f}"
        )

        print(
            f"Baseline F2: {baseline_metrics['f2']:.4f}"
        )

        print(
            f"Optimised F2: {optimised_metrics['f2']:.4f}"
        )

        print(
            f"Optimised Recall: {optimised_metrics['recall']:.4f}"
        )

    with open(
        output_dir / "threshold_comparison.json", "w"
    ) as f:
        json.dump(summary, f, indent=4)

    comparison = []

    for result in summary:
        comparison.append({
            "model": result["model"],
            "threshold": result["selected_threshold"],
            "baseline_f1": result["baseline_0.5"]["f1"],
            "optimised_f1": result["optimised"]["f1"],
            "baseline_recall": result["baseline_0.5"]["recall"],
            "optimised_recall": result["optimised"]["recall"],
            "baseline_f2": result["baseline_0.5"]["f2"],
            "optimised_f2": result["optimised"]["f2"],
            "roc_auc": result["optimised"]["roc_auc"],
            "pr_auc": result["optimised"]["pr_auc"],
            "brier_score": result["optimised"]["brier_score"]
        })

    pd.DataFrame(comparison).to_csv(
        output_dir / "threshold_comparison.csv",
        index=False
    )

    print("\nFINAL COMPARISON")

    print(
        pd.DataFrame(comparison).to_string(index=False)
    )


def main():
    for name in ["ibm_telco", "cell2cell"]:
        process_dataset(name)


if __name__ == "__main__":
    main()
