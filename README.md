# Project 2 — Transaction Anomaly Detection (Python + scikit-learn)

This project builds an end-to-end **audit analytics** pipeline to flag suspicious transactions:
- Generates / uses a transaction dataset (`data/transactions.csv`)
- Performs EDA and produces charts
- Trains:
  - Supervised model (Logistic Regression pipeline)
  - Optional unsupervised model (Isolation Forest)
- Scores transactions and outputs the top-risk list

## Why this is relevant to Deloitte
Audit teams often:
- Screen large transaction populations
- Identify anomalies (duplicates, split payments, threshold behavior)
- Prioritize samples for review

This project demonstrates **ML model development** + **audit context**.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run: EDA
```bash
python -m src.eda_report
```
Outputs:
- `reports/amount_hist.png`
- `reports/anomaly_rate_by_category.png`

## Run: Train models
```bash
python -m src.train_model
```
Outputs:
- `artifacts/logreg_pipeline.joblib`
- `artifacts/metrics.txt`
- `artifacts/top200_anomalies.csv` (unsupervised)

## Run: Score transactions
```bash
python -m src.score_transactions
```
Outputs:
- `reports/top200_scored.csv`

# Transaction Anomaly Detection for Audit Analytics

## Overview
This project implements a machine learning pipeline to identify and prioritize anomalous financial transactions for audit review using supervised and unsupervised learning techniques.

## Methodology
- Supervised classification using Logistic Regression
- Unsupervised anomaly detection using Isolation Forest
- Feature engineering and class imbalance handling
- Model evaluation using AUC (>0.95)

## Output
Transactions are scored and ranked by risk, with the top high-risk transactions surfaced for manual audit review.

## Tech Stack
Python, Pandas, NumPy, scikit-learn


