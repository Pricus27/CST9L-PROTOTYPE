"""Fit the models used by the prototype app on all 51,047 labeled Cell2Cell customers.

- Recommended model, S1 | None: logistic-regression stacking of the seven learners, trained without
  SMOTE or a separate calibrator (Results and Discussion, Section 3.4).
- Baseline, B1 | SMOTE: hard majority vote of the five learners of Bhuria et al. [9], with SMOTE
  fitted on the training data only. The app shows its vote beside the recommended model.

The learners, preprocessing and settings are the ones in ../common.py, so the app uses exactly the
pipeline evaluated in the paper. Run from the churn_project folder:

    py -3.12 app/train_final_model.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import *   # noqa: E402,F403  (loads cell2celltrain.csv and defines the pipeline)
import joblib          # noqa: E402

OUT = Path(__file__).resolve().parent / 'model'
OUT.mkdir(exist_ok=True)
inner = StratifiedKFold(N_INNER, shuffle=True, random_state=SEED)
t_start = time.perf_counter()

# ---- recommended model: S1 | None ----
Z = np.zeros((len(y), len(LEARNERS)))
learners = {}
for j, name in enumerate(LEARNERS):
    t0 = time.perf_counter()
    Z[:, j] = cross_val_predict(make_learner(name, 'none'), X, y, cv=inner, method='predict_proba')[:, 1]
    learners[name] = make_learner(name, 'none').fit(X, y)
    print(f'S1 learner {name:5s} done in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)
meta = LogisticRegression(max_iter=1000).fit(Z, y)
# out-of-fold stack probabilities for the training customers, used only to place a new score in context
oof_s1 = cross_val_predict(LogisticRegression(max_iter=1000), Z, y, cv=inner, method='predict_proba')[:, 1]

# ---- baseline: B1 | SMOTE ----
baseline = {}
for name in BASELINE:
    t0 = time.perf_counter()
    baseline[name] = make_learner(name, 'smote').fit(X, y)
    print(f'B1 learner {name:5s} done in {(time.perf_counter() - t0) / 60:.1f} min', flush=True)

# ---- values the app needs to build a customer record ----
defaults = {c: (float(X[c].median()) if c in num_cols else X[c].mode(dropna=True).iloc[0]) for c in X.columns}
cat_options = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in cat_cols}

bundle = dict(
    learners=learners, meta=meta, baseline=baseline,
    learner_names=LEARNERS, baseline_names=BASELINE,
    feature_columns=list(X.columns), num_cols=list(num_cols), cat_cols=list(cat_cols),
    zero_as_missing=list(ZERO_AS_MISSING), defaults=defaults, cat_options=cat_options,
    oof_s1_sorted=np.sort(oof_s1), n_rows=int(len(y)), churn_rate=float(y.mean()),
    meta_coef=dict(zip(LEARNERS, meta.coef_[0].round(3).tolist())), meta_intercept=float(meta.intercept_[0]),
    cost_defaults=dict(gamma=GAMMA, value=VALUE, cost=COST),
    trained_at=time.strftime('%Y-%m-%d %H:%M'), seed=SEED,
    versions={m.__name__: m.__version__ for m in [sklearn, imblearn, xgboost, lightgbm, catboost, np, pd]},
)
joblib.dump(bundle, OUT / 'final_model.joblib', compress=3)
print(f'Saved {OUT / "final_model.joblib"} after {(time.perf_counter() - t_start) / 60:.1f} min')
print('Meta-learner weights:', bundle['meta_coef'])
