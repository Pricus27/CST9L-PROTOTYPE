# Working prototype: churn retention app

A Streamlit app that puts the study's recommended model to work. It scores Cell2Cell customers with
**S1 | None** (logistic-regression stacking of seven learners, no SMOTE), decides whom to contact with a
retention offer using the cost-based threshold t* = c / (γV), and explains each score with TreeSHAP.
The baseline from Bhuria et al. [9], **B1 | SMOTE** (hard vote of five learners with SMOTE), is shown
beside it for comparison.

## What it does

| Tab | Use |
|---|---|
| Score one customer | Pick a holdout customer or a typical customer, edit the key fields, and get the churn probability, the contact decision, the expected value of an offer, the baseline's vote, and the top SHAP drivers |
| Score a customer list | Score the 20,000 holdout customers or an uploaded CSV, see the contact list size, expected churners and expected campaign profit, and download all scores |
| About the model | How the model works, its validated cross-validation results, and its limits |

The sidebar sets the offer assumptions (acceptance rate γ, retained value V, offer cost c). The contact
threshold and every decision update immediately.

## How to run (Windows, from the `churn_project` folder)

1. Create the app environment (reuses the ML libraries of Python 3.12 and adds Streamlit):

   ```powershell
   py -3.12 -m venv --system-site-packages app\.venv
   app\.venv\Scripts\python.exe -m pip install streamlit
   ```

2. Train the models once (about 10 minutes on a 12-core laptop). This writes `app/model/final_model.joblib`:

   ```powershell
   py -3.12 app\train_final_model.py
   ```

3. Start the app and open http://localhost:8501:

   ```powershell
   app\.venv\Scripts\streamlit.exe run app\app.py
   ```

`data/cell2celltrain.csv` and `data/cell2cellholdout.csv` must be present (see `data/README.md`).

## Files

```
app/train_final_model.py   fits S1 | None and B1 | SMOTE on all 51,047 labeled customers
app/model_core.py          cleaning, scoring, threshold and SHAP explanation (no UI code)
app/app.py                 the Streamlit interface
app/model/                 the trained models (created by step 2, not committed)
```

## Limits

- Trained on one U.S. dataset without time order; other markets need local data first.
- γ, V and c are assumptions, so expected profits are illustrative.
- SHAP explains the CatBoost learner, not the whole stack, and shows association, not cause.
- The holdout file has no churn labels, so list results are expectations, not measured outcomes.
