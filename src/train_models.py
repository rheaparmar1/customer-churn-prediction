# TODO: Train and evaluate multiple classifiers; save the best to models/.
# Steps to implement:
#   - Encode remaining categoricals (one-hot or ordinal)
#   - Handle class imbalance with SMOTE (imbalanced-learn)
#   - Train: Logistic Regression, Random Forest, XGBoost
#   - Evaluate with ROC-AUC, precision, recall, F1 (focus on minority class)
#   - Perform cross-validation and hyperparameter tuning (GridSearchCV)
#   - Save best model to models/ using joblib

import pandas as pd
from sklearn.pipeline import Pipeline


def build_pipeline(model) -> Pipeline:
    # TODO: implement preprocessing + model pipeline
    pass


def train_and_evaluate(X_train, X_test, y_train, y_test):
    # TODO: implement
    pass


def save_model(model, path: str) -> None:
    # TODO: implement using joblib.dump
    pass
