import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

CAT_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

DATA_PATH = "data/cleaned_telco_churn.csv"
MODEL_PATH = "models/best_model.pkl"
RESULTS_PATH = "visuals/model_comparison.csv"


def load_data(path: str):
    df = pd.read_csv(path)
    return df.drop(columns=["Churn"]), df["Churn"]


def build_preprocessor() -> ColumnTransformer:
    # Scale numerics; one-hot encode categoricals (ignore unseen categories at predict time)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )


def build_pipeline(model) -> ImbPipeline:
    # imblearn Pipeline applies SMOTE only during fit(), not during predict()
    return ImbPipeline([
        ("preprocessor", build_preprocessor()),
        ("smote", SMOTE(random_state=42)),
        ("classifier", model),
    ])


def _evaluate(pipeline: ImbPipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall":    round(recall_score(y_test, y_pred), 4),
        "F1":        round(f1_score(y_test, y_pred), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_prob), 4),
    }


def save_model(model, path: str) -> None:
    joblib.dump(model, path)


def train_and_evaluate(X_train, X_test, y_train, y_test):
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            eval_metric="logloss", random_state=42, verbosity=0,
        ),
        # Two hidden layers; tanh handles scaled inputs well
        "MLP Classifier": MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="tanh",
            max_iter=500, random_state=42,
        ),
    }

    rows, fitted = [], {}
    for name, model in candidates.items():
        print(f"  Training {name}...", end=" ", flush=True)
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)
        metrics = _evaluate(pipeline, X_test, y_test)
        fitted[name] = pipeline
        rows.append({"Model": name, **metrics})
        print(f"Recall={metrics['Recall']:.4f}  ROC-AUC={metrics['ROC-AUC']:.4f}")

    results_df = (
        pd.DataFrame(rows)
        .sort_values("Recall", ascending=False)
        .reset_index(drop=True)
    )
    best_name = results_df.iloc[0]["Model"]
    return results_df, best_name, fitted[best_name]


def run_training() -> None:
    print("Loading data...")
    X, y = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")
    print(f"  Train churn rate: {y_train.mean():.1%}  "
          f"Test churn rate: {y_test.mean():.1%}")

    print("\nTraining models...")
    results_df, best_name, best_pipeline = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    print("\n" + "=" * 62)
    print(results_df.to_string(index=False))
    print("=" * 62)
    print(f"\nBest model (by Recall): {best_name}")

    os.makedirs("models", exist_ok=True)
    save_model(best_pipeline, MODEL_PATH)
    print(f"Saved best model -> {MODEL_PATH}")

    os.makedirs("visuals", exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"Saved comparison table -> {RESULTS_PATH}")


if __name__ == "__main__":
    run_training()
