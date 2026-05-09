# TODO: Generate SHAP explanations for the trained model and save plots to visuals/.
# Steps to implement:
#   - Load best model from models/ using joblib
#   - Create a SHAP explainer (TreeExplainer for XGBoost/RF, LinearExplainer for LR)
#   - Compute SHAP values on the test set
#   - Plot: summary plot (beeswarm), bar plot of mean |SHAP|, waterfall for a single prediction
#   - Save all SHAP figures to visuals/

import shap
import matplotlib.pyplot as plt


def compute_shap_values(model, X_test):
    # TODO: implement
    pass


def plot_shap_summary(shap_values, X_test) -> None:
    # TODO: implement
    pass


def plot_shap_waterfall(shap_values, idx: int = 0) -> None:
    # TODO: implement — show explanation for one customer prediction
    pass
