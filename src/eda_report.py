from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main(data_path: str = "data/transactions.csv") -> None:
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    Path("reports").mkdir(exist_ok=True)

    # 1) Amount distribution
    plt.figure()
    df["amount"].clip(upper=df["amount"].quantile(0.99)).hist(bins=50)
    plt.title("Transaction Amount Distribution (clipped at 99th pct)")
    plt.xlabel("Amount")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("reports/amount_hist.png", dpi=160)
    plt.close()

    # 2) Anomaly rate by category
    rate = df.groupby("category")["label_anomalous"].mean().sort_values(ascending=False)
    plt.figure()
    rate.plot(kind="bar")
    plt.title("Anomaly Rate by Category")
    plt.xlabel("Category")
    plt.ylabel("Anomaly Rate")
    plt.tight_layout()
    plt.savefig("reports/anomaly_rate_by_category.png", dpi=160)
    plt.close()

    print("Wrote reports/amount_hist.png and reports/anomaly_rate_by_category.png")

if __name__ == "__main__":
    main()
