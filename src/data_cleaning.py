# TODO: Load the raw Telco CSV from data/ and return a cleaned DataFrame.
# Steps to implement:
#   - Drop or impute missing values (TotalCharges has blank strings)
#   - Convert TotalCharges from object to float
#   - Encode binary yes/no columns to 0/1
#   - Convert Churn target column to integer (0/1)
#   - Optionally drop customerID (not predictive)
#   - Return train/test splits ready for modelling

import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    # TODO: implement
    pass


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # TODO: implement
    pass


def split(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2):
    # TODO: implement
    pass
