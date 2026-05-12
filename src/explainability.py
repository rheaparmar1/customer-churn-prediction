"""
SHAP explainability for the customer churn Logistic Regression model.

Why SHAP?
  Standard feature importances only tell you *how much* a feature mattered
  globally.  SHAP (SHapley Additive exPlanations) assigns each feature a
  contribution to *each individual prediction*, letting us answer both:
    - "What drives churn across all customers?" (summary plot)
    - "Why was THIS customer flagged as high-risk?" (waterfall plot)
"""

import sys
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for saving to file
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split

MODEL_PATH   = "models/best_model.pkl"
DATA_PATH    = "data/cleaned_telco_churn.csv"
VISUALS_DIR  = "visuals"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_feature_names(raw_names: list[str]) -> list[str]:
    """Strip ColumnTransformer prefixes (num__ / cat__) for readable labels."""
    return [n.split("__", 1)[-1] for n in raw_names]


def _load_artifacts():
    """Return (pipeline, preprocessor, classifier, feature_names_clean)."""
    pipe       = joblib.load(MODEL_PATH)
    pre        = pipe.named_steps["preprocessor"]
    clf        = pipe.named_steps["classifier"]
    raw_names  = list(pre.get_feature_names_out())
    clean_names = _clean_feature_names(raw_names)
    return pipe, pre, clf, clean_names


def _prepare_test_set(pre, random_state: int = 42):
    """Recreate the exact train/test split used during training and return
    transformed arrays so SHAP receives the same numeric input as the model."""
    df = pd.read_csv(DATA_PATH)
    X  = df.drop(columns=["Churn"])
    y  = df["Churn"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    X_test_t  = pre.transform(X_test)   # (n_test, 45) numpy array
    X_train_t = pre.transform(
        train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)[0]
    )
    return X_train_t, X_test_t, X_test.reset_index(drop=True), y_test.reset_index(drop=True)


# ── SHAP computation ──────────────────────────────────────────────────────────

def compute_shap_values(clf, X_background: np.ndarray, X_explain: np.ndarray):
    """
    Use LinearExplainer — the right choice for Logistic Regression.

    LinearExplainer computes exact SHAP values by decomposing the linear
    decision boundary: each feature's contribution equals its coefficient
    times (feature_value - feature_mean_on_background).

    Values are in log-odds space (the LR link function).
    """
    explainer   = shap.LinearExplainer(clf, X_background)
    shap_values = explainer.shap_values(X_explain)   # shape (n, 45), positive class
    return explainer, shap_values


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_shap_summary(shap_values: np.ndarray,
                      X_test_t: np.ndarray,
                      feature_names: list[str]) -> None:
    """
    Beeswarm summary plot — one dot per customer per feature.

    How to read it:
      - Features are ranked top-to-bottom by mean |SHAP value| (most impactful first).
      - Dot colour = feature value (red = high, blue = low).
      - Dot x-position = SHAP contribution to log-odds of churn.
        Right of centre → pushed prediction toward churn.
        Left of centre  → pushed prediction away from churn.
    """
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test_t,
        feature_names=feature_names,
        show=False,
        plot_size=(12, 7),
    )
    plt.title("SHAP Summary — Feature Impact on Churn Prediction", pad=14)
    plt.tight_layout()
    out = os.path.join(VISUALS_DIR, "shap_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}")


def plot_shap_waterfall(explainer,
                        shap_values: np.ndarray,
                        X_test_t: np.ndarray,
                        feature_names: list[str],
                        clf,
                        X_test_raw: pd.DataFrame) -> None:
    """
    Waterfall plot for a single high-risk customer.

    How to read it:
      - Starts at E[f(x)] (average model output, in log-odds).
      - Each bar adds or subtracts that feature's contribution.
      - Ends at f(x), the model's output for this customer.
      - Red bars push toward churn; blue bars push away from churn.

    We pick the test customer with the highest predicted churn probability
    so the explanation is most informative.
    """
    probs = clf.predict_proba(X_test_t)[:, 1]
    idx   = int(np.argmax(probs))

    exp = shap.Explanation(
        values        = shap_values[idx],
        base_values   = explainer.expected_value,
        data          = X_test_t[idx],
        feature_names = feature_names,
    )

    plt.figure()
    shap.plots.waterfall(exp, show=False)
    plt.title(
        f"SHAP Waterfall — Customer #{idx}  "
        f"(predicted churn probability: {probs[idx]:.1%})",
        pad=14,
    )
    plt.tight_layout()
    out = os.path.join(VISUALS_DIR, "shap_waterfall.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {out}  [customer index {idx}, P(churn)={probs[idx]:.1%}]")

    # Print the top drivers for this customer
    contributions = pd.Series(shap_values[idx], index=feature_names)
    top_pos = contributions.nlargest(5)
    top_neg = contributions.nsmallest(3)
    print(f"\n  Top churn-INCREASING features for customer #{idx}:")
    for feat, val in top_pos.items():
        print(f"    {feat:<40s}  +{val:.4f}")
    print(f"\n  Top churn-DECREASING features for customer #{idx}:")
    for feat, val in top_neg.items():
        print(f"    {feat:<40s}  {val:.4f}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run_explainability() -> None:
    print("Loading model and data...")
    pipe, pre, clf, feature_names = _load_artifacts()
    X_train_t, X_test_t, X_test_raw, y_test = _prepare_test_set(pre)
    print(f"  Test set: {X_test_t.shape[0]} samples, {X_test_t.shape[1]} features")

    print("\nComputing SHAP values...")
    explainer, shap_values = compute_shap_values(clf, X_train_t, X_test_t)
    print(f"  SHAP array shape: {shap_values.shape}")

    os.makedirs(VISUALS_DIR, exist_ok=True)

    print("\nGenerating plots...")
    plot_shap_summary(shap_values, X_test_t, feature_names)
    plot_shap_waterfall(explainer, shap_values, X_test_t, feature_names, clf, X_test_raw)

    # Global feature importance summary
    mean_abs = pd.Series(
        np.abs(shap_values).mean(axis=0), index=feature_names
    ).sort_values(ascending=False)
    print("\n  Top 10 features by mean |SHAP value|:")
    for feat, val in mean_abs.head(10).items():
        print(f"    {feat:<40s}  {val:.4f}")


if __name__ == "__main__":
    # Allow running as: python -m src.explainability
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    run_explainability()
