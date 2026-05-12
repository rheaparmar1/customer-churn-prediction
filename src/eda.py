import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

VISUALS_DIR = "visuals"

sns.set_theme(style="whitegrid", palette="muted")


def plot_churn_distribution(df: pd.DataFrame) -> None:
    counts = df["Churn"].value_counts().rename({0: "No Churn", 1: "Churn"})
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"], width=0.5)
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Customers")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    fig.savefig(f"{VISUALS_DIR}/churn_distribution.png", dpi=150)
    plt.close(fig)


def plot_tenure_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for churn_val, label, color in [(0, "No Churn", "#4C72B0"), (1, "Churn", "#DD8452")]:
        subset = df.loc[df["Churn"] == churn_val, "tenure"]
        ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    ax.set_title("Tenure Distribution by Churn")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{VISUALS_DIR}/tenure_distribution.png", dpi=150)
    plt.close(fig)


def plot_monthly_charges_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for churn_val, label, color in [(0, "No Churn", "#4C72B0"), (1, "Churn", "#DD8452")]:
        subset = df.loc[df["Churn"] == churn_val, "MonthlyCharges"]
        ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    ax.set_title("Monthly Charges Distribution by Churn")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(f"{VISUALS_DIR}/monthly_charges_distribution.png", dpi=150)
    plt.close(fig)


def plot_contract_churn_rate(df: pd.DataFrame) -> None:
    rates = (
        df.groupby("Contract")["Churn"]
        .mean()
        .mul(100)
        .reset_index()
        .rename(columns={"Churn": "ChurnRate"})
        .sort_values("ChurnRate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(rates["Contract"], rates["ChurnRate"], color="#4C72B0", width=0.5)
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, rates["ChurnRate"].max() * 1.2)
    plt.tight_layout()
    fig.savefig(f"{VISUALS_DIR}/contract_churn_rate.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    fig.savefig(f"{VISUALS_DIR}/correlation_heatmap.png", dpi=150)
    plt.close(fig)


def run_all(df: pd.DataFrame) -> None:
    plot_churn_distribution(df)
    plot_tenure_distribution(df)
    plot_monthly_charges_distribution(df)
    plot_contract_churn_rate(df)
    plot_correlation_heatmap(df)
