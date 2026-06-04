# Market Basket Analysis — Streamlit App

Upload a transaction CSV, set your support/confidence/lift thresholds, and get:
- Association rules table with search/filter
- Frequent itemsets table
- Interactive affinity graph (hover for lift, confidence, count)
- One-click Excel download

## Local run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Railway

1. Push this folder to a GitHub repository
2. Go to https://railway.app and click **New Project**
3. Select **Deploy from GitHub repo** and choose your repo
4. Railway auto-detects the Procfile — no extra config needed
5. Click **Deploy** — your app will be live in ~2 minutes

## CSV format expected
```
TransactionID,Item
T001,Milk
T001,Bread
T002,Eggs
```
Column names are configurable in the sidebar.
