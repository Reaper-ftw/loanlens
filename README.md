# LoanLens — Approval Calculator

This is a direct-to-user Streamlit calculator. Visitors only enter their income, credit score, debt-to-income ratio, savings, collateral value, and employment status; the app returns an estimated approval percentage.

## Included model

The supplied CSV was cleaned and used to train the included model. Its 50 rows without a loan-decision label were excluded; missing input values in the remaining 950 labelled records were filled with median values for numeric fields and the most frequent value for categorical fields. The saved model uses six inputs: income, credit score, debt-to-income ratio, savings, collateral value, and employment status.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Commit `app.py`, `requirements.txt`, `loan_approval_model.joblib`, and `metrics.json` to GitHub. In Streamlit Community Cloud, select `app.py` as the entry point and deploy. No visitor upload or model training is required.

## Retrain later

To retrain after replacing `data/loan_approval_data.csv`, run:

```powershell
python train_model.py
```
