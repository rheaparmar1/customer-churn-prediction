# TODO: End-to-end pipeline entrypoint — run the full workflow from the command line.
# Planned steps:
#   1. Load and clean data  (src/data_cleaning.py)
#   2. Run EDA and save visuals  (src/eda.py)
#   3. Train models and save best  (src/train_models.py)
#   4. Generate SHAP explanations  (src/explainability.py)

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def main():
    print("Pipeline not yet implemented. See individual modules in src/.")
    # TODO: wire up steps 1-4


if __name__ == "__main__":
    main()
