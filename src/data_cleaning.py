import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is stored as string; blank strings are new customers with 0 tenure
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    # Drop the 11 rows where TotalCharges couldn't be parsed (all have tenure == 0)
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    # Target: Yes/No → 1/0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # customerID carries no signal
    df = df.drop(columns=["customerID"])

    return df


def save_cleaned(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def split(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
