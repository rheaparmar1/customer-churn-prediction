import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_cleaning import load_raw, clean, save_cleaned
from eda import run_all
from train_models import run_training
from explainability import run_explainability

RAW_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEANED_PATH = "data/cleaned_telco_churn.csv"


def main():
    print("Step 1 - Loading and cleaning data...")
    df_raw = load_raw(RAW_PATH)
    print(f"  Raw shape: {df_raw.shape}")
    df_clean = clean(df_raw)
    print(f"  Cleaned shape: {df_clean.shape}")
    print(f"  Churn rate: {df_clean['Churn'].mean():.1%}")
    save_cleaned(df_clean, CLEANED_PATH)
    print(f"  Saved cleaned CSV -> {CLEANED_PATH}")

    print("\nStep 2 - Generating EDA visuals...")
    run_all(df_clean)
    print("  Saved 5 PNGs -> visuals/")

    print("\nStep 3 - Training models...")
    run_training()

    print("\nStep 4 - SHAP explainability...")
    run_explainability()

    print("\nAll steps complete.")


if __name__ == "__main__":
    main()
