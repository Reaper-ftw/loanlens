# Loan Lenz — Approval Calculator

A direct-to-user Streamlit calculator. Visitors enter income, credit score, debt-to-income ratio, savings, collateral value, and employment status; the app returns an estimated approval percentage.

## Live demo

[Open Loan Lenz](https://ndl3ggw6pzmx5bcbj4pym2.streamlit.app/)

## Included model

The supplied CSV was cleaned and used to train the included model. Its 50 rows without a loan-decision label were excluded; missing input values in the remaining 950 labelled records were filled with median values for numeric fields and the most frequent value for categorical fields. The saved model uses six inputs: income, credit score, debt-to-income ratio, savings, collateral value, and employment status.

## Explain an estimate

After calculating a score, select **Explain this estimate**. The configured AI provider receives only the rounded model score and explains what it represents. The dashboard's input reference ranges are fixed display rules.

Set `GROQ_API_KEY` for GroqCloud (GPT-OSS 120B), `XAI_API_KEY` for xAI (Grok), or `OPENAI_API_KEY` for OpenAI. If multiple keys are configured, the app prefers GroqCloud, then xAI, then OpenAI. Set the key as an environment variable or a top-level value in `.streamlit/secrets.toml` locally. On Streamlit Community Cloud, use the app's **Settings → Secrets** panel. Keep the key out of GitHub. API requests from viewers use the configured API account's quota. With no key or if the API call fails, the app displays a built-in explanation.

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
