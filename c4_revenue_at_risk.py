"""c4_revenue_at_risk.py -- Part C, task C4: revenue at risk and the retention priority list.
Run from the project folder:  python c4_revenue_at_risk.py
Needs outputs/test_scores.csv (Part B), outputs/segments.csv (C2) and data/clean/subscribers.csv (Part A)."""

import os
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
scores = pd.read_csv(os.path.join("outputs", "test_scores.csv"))        # the 480 Part B test subscribers
segments = pd.read_csv(os.path.join("outputs", "segments.csv"))

# ---- the best Ridge pipeline of C3 (same split, same grid), fitted on stayers' training rows ----
stayers = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(stayers[FEATURES], stayers[TARGET], test_size=0.2, random_state=42)
search = GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                      {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
ridge = search.best_estimator_
print("Ridge spend model: best alpha", search.best_params_["model__alpha"])

# ---- predict the next recharge for EVERY test subscriber, including those who left ----
table = scores.merge(subs[["subscriber_id"] + FEATURES], on="subscriber_id", how="left") \
              .merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
assert len(table) == 480 and table[FEATURES].notna().all().all(), "test subscribers or features missing"
table["predicted_next_recharge_inr"] = ridge.predict(table[FEATURES])
table["revenue_at_risk_inr"] = table["churn_probability"] * table["predicted_next_recharge_inr"]

# ---- the 15 subscribers with the highest revenue at risk ----
columns = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
           "segment_name", "churned"]
top15 = table.sort_values("revenue_at_risk_inr", ascending=False).head(15)[columns].reset_index(drop=True)
top15.to_csv(os.path.join("outputs", "retention_priority.csv"), index=False)

pd.set_option("display.width", 200)
print("\nTop 15 by revenue at risk")
print(top15.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
total = top15["revenue_at_risk_inr"].sum()
n_churned = int(top15["churned"].sum())
print(f"\nSum of revenue at risk of the 15: INR {total:,.0f}")
print(f"Of the 15, {n_churned} actually churned (base rate in the test set: {scores['churned'].mean():.0%})")

check = pd.read_csv(os.path.join("outputs", "retention_priority.csv"))
print("\nChecks against the brief")
print(f"  [{'PASS' if len(check) == 15 and list(check.columns) == columns else 'FAIL'}] retention_priority.csv has 15 rows and the stated columns")
print(f"  [{'PASS' if n_churned >= 9 else 'FAIL'}] at least 9 of the 15 churned: {n_churned} (reference about 12)")
print(f"  [{'PASS' if check['revenue_at_risk_inr'].is_monotonic_decreasing else 'FAIL'}] list is sorted from highest revenue at risk")
print(f"  [{'PASS' if check['segment_name'].notna().all() else 'FAIL'}] every priority subscriber has a segment name")
