from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["log_amount"] = np.log1p(df["amount"])
    df["near_5k"] = ((df["amount"] >= 4500) & (df["amount"] < 5000)).astype(int)
    df["over_20k"] = (df["amount"] >= 20000).astype(int)
    df["dup_invoice"] = df.duplicated(subset=["invoice_id"], keep=False).astype(int)
    return df

def score(data_path: str = "data/transactions.csv", model_path: str = "artifacts/logreg_pipeline.joblib") -> None:
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_model.py first.")
    model = joblib.load(model_path)

    df = pd.read_csv(data_path)
    df_feat = add_features(df)

    X = df_feat.drop(columns=["label_anomalous", "anomaly_type"])
    proba = model.predict_proba(X)[:,1]
    df_out = df_feat[["txn_id","date","vendor","category","amount","currency","payment_method","approver_level","invoice_id","label_anomalous","anomaly_type"]].copy()
    df_out["risk_score"] = proba

    Path("reports").mkdir(exist_ok=True)
    df_out.sort_values("risk_score", ascending=False).head(200).to_csv("reports/top200_scored.csv", index=False)
    print("Wrote reports/top200_scored.csv")

if __name__ == "__main__":
    score()
