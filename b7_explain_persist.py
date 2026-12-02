"""b7_explain_persist.py -- Part B, task B7: explain, persist and score.
Run from the project folder:  python b7_explain_persist.py     (about one minute: it retunes first)
Order of use of the data:  train rows (tune + fit)  ->  validation rows (thresholds, model choice)
                           ->  test rows (scoring only, after everything is fixed)."""

import os
import joblib
import numpy as np
import pandas as pd

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features, make_splits
from tuning import cheapest_threshold, tune_models

os.makedirs("outputs", exist_ok=True)

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
train, val, test = make_splits(build_features(subs, rech))
cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---- same steps as B6: tune on train, choose the model by VALIDATION cost ----
lr_search, rf_search = tune_models(train[cols], train[TARGET])
models = {"Logistic regression": lr_search.best_estimator_, "Random forest": rf_search.best_estimator_}
val_cost = {}
threshold = {}
for name, model in models.items():
    t, c, _ = cheapest_threshold(val[TARGET], model.predict_proba(val[cols])[:, 1])
    threshold[name], val_cost[name] = t, c
selected_name = min(val_cost, key=val_cost.get)
selected = models[selected_name]
print(f"Selected model (lowest validation cost): {selected_name}, threshold {threshold[selected_name]:.2f}")

# ---------------- (a) Explain ----------------
rf = models["Random forest"]
names = [n.split("__", 1)[1] for n in rf.named_steps["prep"].get_feature_names_out()]   # drop 'num__' / 'cat__'
importance = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
print("\n(a) Five most important random-forest features")
for feature, value in importance.head(5).items():
    print(f"   {feature:<24} {value:.3f}")

lr = models["Logistic regression"]
lr_names = [n.split("__", 1)[1] for n in lr.named_steps["prep"].get_feature_names_out()]
coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr_names)
print("\n    Logistic-regression coefficients (numeric features are standardised, so sizes are comparable)")
for feature in ["support_calls_90d", "tenure_months", "n_failed_6m", "recency_days", "n_success_6m"]:
    sign = "+" if coef[feature] > 0 else "-"
    print(f"   {feature:<24} {coef[feature]:+.2f}  ({sign})")

# ---------------- (b) Save, reload, compare ----------------
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
joblib.dump(selected, MODEL_PATH)
reloaded = joblib.load(MODEL_PATH)
original_proba = selected.predict_proba(test[cols])[:, 1]
reloaded_proba = reloaded.predict_proba(test[cols])[:, 1]
original_flags = (original_proba >= threshold[selected_name]).astype(int)
reloaded_flags = (reloaded_proba >= threshold[selected_name]).astype(int)
same_proba = bool(np.array_equal(original_proba, reloaded_proba))
same_flags = bool(np.array_equal(original_flags, reloaded_flags))
print(f"\n(b) Saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1024:.0f} KB)")
print("    reloaded probabilities identical to the original:", same_proba)
print("    reloaded alert decisions identical to the original:", same_flags)

# ---------------- (c) test_scores.csv ----------------
scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].to_numpy(),
                       "churn_probability": original_proba,
                       "churned": test[TARGET].to_numpy()})
SCORES_PATH = os.path.join("outputs", "test_scores.csv")
scores.to_csv(SCORES_PATH, index=False)
check = pd.read_csv(SCORES_PATH)
print(f"\n(c) Wrote {SCORES_PATH}: {len(check)} rows, columns {list(check.columns)}")

# ---------------- Checks ----------------
print("\nChecks against the brief")
top3 = list(importance.head(3).index)
print(f"  [{'PASS' if top3[0] == 'support_calls_90d' else 'FAIL'}] top forest feature is support_calls_90d: {top3[0]} ({importance.iloc[0]:.3f}; reference about 0.20)")
print(f"  [{'PASS' if {'recency_days', 'tenure_months'} <= set(importance.head(5).index) else 'FAIL'}] recency_days and tenure_months are in the top five")
print(f"  [{'PASS' if coef['support_calls_90d'] > 0 else 'FAIL'}] support_calls_90d coefficient positive ({coef['support_calls_90d']:+.2f}; reference about +1.07)")
print(f"  [{'PASS' if coef['tenure_months'] < 0 else 'FAIL'}] tenure_months coefficient negative ({coef['tenure_months']:+.2f}; reference about -0.51)")
print(f"  [{'PASS' if coef['n_failed_6m'] > 0 else 'FAIL'}] n_failed_6m coefficient positive ({coef['n_failed_6m']:+.2f}; reference about +0.21)")
print(f"  [{'PASS' if same_proba and same_flags else 'FAIL'}] reloaded model reproduces the test predictions exactly")
print(f"  [{'PASS' if len(check) == 480 else 'FAIL'}] test_scores.csv has 480 rows")
print(f"  [{'PASS' if list(check.columns) == ['subscriber_id', 'churn_probability', 'churned'] else 'FAIL'}] test_scores.csv has the stated columns")
print(f"  [{'PASS' if check['subscriber_id'].is_unique and check['churn_probability'].between(0, 1).all() else 'FAIL'}] ids are unique and probabilities are between 0 and 1")
