"""Scoring logic for the prototype: load the saved models, clean raw Cell2Cell rows the same way as the
study, score them, and explain one customer. Kept separate from the Streamlit page so it can be tested."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_PATH = APP_DIR / 'model' / 'final_model.joblib'
HOLDOUT_PATH = ROOT / 'data' / 'cell2cellholdout.csv'

# fields shown in the single-customer form: the strongest SHAP drivers plus a few the team would know
FORM_NUMERIC = ['MonthsInService', 'CurrentEquipmentDays', 'MonthlyMinutes', 'PercChangeMinutes',
                'MonthlyRevenue', 'TotalRecurringCharge', 'OverageMinutes', 'DroppedCalls',
                'CustomerCareCalls', 'UniqueSubs']
FORM_CATEGORICAL = ['CreditRating']
LABELS = {
    'MonthsInService': 'Months in service (tenure)',
    'CurrentEquipmentDays': 'Days with current handset',
    'MonthlyMinutes': 'Monthly minutes of use',
    'PercChangeMinutes': 'Change in minutes vs. earlier months (%)',
    'MonthlyRevenue': 'Monthly revenue',
    'TotalRecurringCharge': 'Total recurring charge',
    'OverageMinutes': 'Overage minutes',
    'DroppedCalls': 'Dropped calls',
    'CustomerCareCalls': 'Customer-care calls',
    'UniqueSubs': 'Subscriptions on the account',
    'CreditRating': 'Credit rating',
}


def load_bundle(path=MODEL_PATH):
    """The saved pipelines use classes defined in ../common.py, so that module must be importable."""
    sys.path.insert(0, str(ROOT))
    import common  # noqa: F401
    import joblib
    return joblib.load(path)


def prepare(raw: pd.DataFrame, b: dict):
    """Apply the study's fixed cleaning rules (same as score_holdout.py) and return (ids, features)."""
    missing = [c for c in b['feature_columns'] if c not in raw.columns]
    if missing:
        raise ValueError(f'{len(missing)} required Cell2Cell columns are missing, e.g. {missing[:5]}')
    ids = raw['CustomerID'].to_numpy() if 'CustomerID' in raw.columns else np.arange(1, len(raw) + 1)
    H = raw[b['feature_columns']].copy()
    obj = [c for c in H.columns if not pd.api.types.is_numeric_dtype(H[c])]
    H[obj] = H[obj].replace('Unknown', np.nan)
    for c in b['zero_as_missing']:
        H[c] = H[c].replace(0, np.nan)
    for c in b['num_cols']:
        if c in obj:
            vals = set(H[c].dropna().unique())
            if vals and vals <= {'Yes', 'No'}:
                H[c] = H[c].map({'Yes': 1, 'No': 0}).astype(float)
            else:
                H[c] = pd.to_numeric(H[c], errors='coerce')
        H[c] = H[c].astype(float)
    for c in b['cat_cols']:
        H[c] = H[c].astype(object).where(H[c].notna(), np.nan)
    return ids, H


def score(H: pd.DataFrame, b: dict):
    """Return the stack probability, the baseline's number of churn votes (0-5), and each learner's probability."""
    Z = np.column_stack([b['learners'][n].predict_proba(H)[:, 1] for n in b['learner_names']])
    p = b['meta'].predict_proba(Z)[:, 1]
    votes = np.column_stack([np.asarray(b['baseline'][n].predict(H)).astype(int).ravel()
                             for n in b['baseline_names']])
    return p, votes.sum(1), pd.DataFrame(Z, columns=b['learner_names'])


def threshold(gamma, value, cost):
    """Section 2.7: contact when gamma * V * p > c, i.e. p > t* = c / (gamma * V)."""
    return cost / (gamma * value)


def risk_level(p):
    return pd.cut(p, [-0.001, 0.2, 0.5, 1.0], labels=['Low (<0.20)', 'Medium (0.20-0.50)', 'High (>0.50)'])


def percentile(p, b):
    """Share of the 51,047 training customers whose out-of-fold score is below p."""
    return np.searchsorted(b['oof_s1_sorted'], p) / len(b['oof_s1_sorted'])


def explain(H1: pd.DataFrame, b: dict, top=8):
    """TreeSHAP values of the CatBoost learner for one customer (Section 2.7), in log-odds units.
    Positive values push this customer's CatBoost score toward churn."""
    from catboost import Pool
    pipe = b['learners']['CAT']
    Xp = pipe[:-1].transform(H1)
    model = pipe.named_steps['model'].model_
    sv = model.get_feature_importance(Pool(Xp, cat_features=b['cat_cols']), type='ShapValues')[0, :-1]
    s = pd.Series(sv, index=[c.replace('missingindicator_', '') for c in Xp.columns]).groupby(level=0).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index)[:top]
