from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
import joblib

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["log_amount"] = np.log1p(df["amount"])
    # approval threshold flags
    df["near_5k"] = ((df["amount"] >= 4500) & (df["amount"] < 5000)).astype(int)
    df["over_20k"] = (df["amount"] >= 20000).astype(int)
    # duplicate invoice flag (simple)
    df["dup_invoice"] = df.duplicated(subset=["invoice_id"], keep=False).astype(int)
    return df

def train_supervised(data_path: str = "data/transactions.csv", out_dir: str = "artifacts") -> None:
    df = pd.read_csv(data_path)
    df = add_features(df)

    y = df["label_anomalous"].astype(int)
    X = df.drop(columns=["label_anomalous", "anomaly_type"])

    numeric = ["amount","log_amount","dayofweek","month","is_weekend","near_5k","over_20k","dup_invoice"]
    categorical = ["vendor","category","currency","payment_method","approver_level"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ]
    )

    clf = LogisticRegression(max_iter=2000, n_jobs=None, class_weight="balanced")
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)

    # probs + metrics
    proba = pipe.predict_proba(X_test)[:,1]
    pred = (proba >= 0.5).astype(int)

    report = classification_report(y_test, pred, digits=3)
    auc = roc_auc_score(y_test, proba)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, Path(out_dir) / "logreg_pipeline.joblib")
    (Path(out_dir) / "metrics.txt").write_text(f"AUC={auc:.4f}\n\n{report}\n", encoding="utf-8")

    print(f"Saved model to {out_dir}/logreg_pipeline.joblib")
    print(f"Saved metrics to {out_dir}/metrics.txt")
    print(f"AUC: {auc:.4f}")

def train_unsupervised(data_path: str = "data/transactions.csv", out_dir: str = "artifacts") -> None:
    """Optional: IsolationForest for unlabeled settings."""
    df = pd.read_csv(data_path)
    df = add_features(df)

    X = df[["log_amount","dayofweek","month","is_weekend","near_5k","over_20k","dup_invoice"]].copy()

    iso = IsolationForest(
        n_estimators=300,
        contamination=0.06,   # approx anomaly rate; tune if needed
        random_state=42
    )
    iso.fit(X)
    scores = -iso.decision_function(X)  # higher => more anomalous

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(iso, Path(out_dir) / "isoforest.joblib")
    df_out = df[["txn_id","date","vendor","amount","invoice_id","label_anomalous","anomaly_type"]].copy()
    df_out["anomaly_score"] = scores
    df_out.sort_values("anomaly_score", ascending=False).head(200).to_csv(Path(out_dir)/"top200_anomalies.csv", index=False)

    print(f"Saved IsolationForest model to {out_dir}/isoforest.joblib")
    print(f"Wrote {out_dir}/top200_anomalies.csv (top suspicious transactions)")

if __name__ == "__main__":
    train_supervised()
    train_unsupervised()
