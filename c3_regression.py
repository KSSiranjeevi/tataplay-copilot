"""c3_regression.py -- Part C, task C3: collinearity, a spend model with Ridge and Lasso, and a stability experiment.
Run from the project folder:  python c3_regression.py"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
pd.set_option("display.width", 200)

# ---------------- (a) collinearity ----------------
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEWING].corr()
print("(a) Correlation matrix")
print(corr.round(3).to_string())
pairs = []
for i, a in enumerate(VIEWING):
    for b in VIEWING[i + 1:]:
        pairs.append((a, b, corr.loc[a, b]))
high = [(a, b, r) for a, b, r in pairs if abs(r) > 0.9]
print("\n    Pairs with absolute correlation above 0.9:")
for a, b, r in sorted(high, key=lambda p: -abs(p[2])):
    print(f"      {a} - {b}: {r:.3f}")
below = [(a, b, r) for a, b, r in pairs if abs(r) <= 0.9]
for a, b, r in below:
    print(f"    (not above the line: {a} - {b}: {r:.3f})")

# ---------------- (b) spend model on subscribers who stayed ----------------
FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
TARGET = "next_cycle_recharge_inr"
stayers = subs[subs["churned"] == 0]
print(f"\n(b) Stayers (churned = 0): {len(stayers)} rows; missing target values among them: {int(stayers[TARGET].isna().sum())}")
X_train, X_test, y_train, y_test = train_test_split(stayers[FEATURES], stayers[TARGET], test_size=0.2, random_state=42)
print(f"    train rows {len(X_train)}, test rows {len(X_test)}")

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def pipe(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


fitted, rows = {}, []
fitted["Linear regression"] = pipe(LinearRegression()).fit(X_train, y_train)
cv_linear = cross_val_score(pipe(LinearRegression()), X_train, y_train, cv=5, scoring="r2").mean()
best = {"Linear regression": ("-", cv_linear)}
for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    search = GridSearchCV(pipe(model), {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
    fitted[name] = search.best_estimator_
    best[name] = (search.best_params_["model__alpha"], search.best_score_)
for name, model in fitted.items():
    pred = model.predict(X_test)
    rows.append({"model": name, "best_alpha": best[name][0], "cv_r2": best[name][1],
                 "test_r2": r2_score(y_test, pred), "test_mae": mean_absolute_error(y_test, pred),
                 "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred)))})
results = pd.DataFrame(rows)
print("\n    Three models (StandardScaler, then the model)")
print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------------- (c) which coefficients does Lasso set to exactly zero? ----------------
coefs = pd.DataFrame({name: fitted[name].named_steps["model"].coef_ for name in fitted}, index=FEATURES)
print("\n(c) Coefficients on standardised features")
print(coefs.round(3).to_string())
zero = [f for f in FEATURES if coefs.loc[f, "Lasso"] == 0.0]
print("    Lasso coefficients that are exactly zero:", zero)

# ---------------- (d) stability experiment ----------------
print("\n(d) Stability: coefficient of hours_watched_per_week over five 80% subsamples of the training rows")
col = FEATURES.index("hours_watched_per_week")
lin_c, ridge_c = [], []
for k in range(5):
    Xs = X_train.sample(frac=0.8, random_state=k)
    ys = y_train.loc[Xs.index]
    lin_c.append(pipe(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[col])
    ridge_c.append(pipe(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[col])
print("    k            0       1       2       3       4")
print("    linear  " + "  ".join(f"{c:6.2f}" for c in lin_c))
print("    ridge   " + "  ".join(f"{c:6.2f}" for c in ridge_c))
lin_std, ridge_std = float(np.std(lin_c, ddof=0)), float(np.std(ridge_c, ddof=0))
print(f"    population standard deviation (np.std, ddof=0): linear {lin_std:.2f}, Ridge(alpha=30) {ridge_std:.2f}")
print(f"    (sample standard deviation, ddof=1, for reference: linear {np.std(lin_c, ddof=1):.2f}, Ridge {np.std(ridge_c, ddof=1):.2f})")

# ---------------- checks ----------------
print("\nChecks against the brief")
want = {("hours_watched_per_week", "hd_hours_per_week"): 0.979, ("hours_watched_per_week", "sports_hours_per_week"): 0.947,
        ("hours_watched_per_week", "channels_watched"): 0.938, ("hd_hours_per_week", "sports_hours_per_week"): 0.927,
        ("hd_hours_per_week", "channels_watched"): 0.921}
got = {(a, b): r for a, b, r in high}
ok = set(got) == set(want) and all(abs(got[k] - want[k]) < 0.01 for k in want)
print(f"  [{'PASS' if ok else 'FAIL'}] exactly five pairs above 0.9, matching the reference values")
print(f"  [{'PASS' if (len(X_train), len(X_test)) == (1508, 378) else 'FAIL'}] split sizes {len(X_train)} / {len(X_test)} (expected 1508 / 378)")
print(f"  [{'PASS' if all(abs(r - 0.993) < 0.01 for r in results['test_r2']) else 'FAIL'}] test R2 about 0.993 for all three models")
print(f"  [{'PASS' if all(abs(m - 20) < 5 for m in results['test_mae']) and all(abs(m - 25) < 5 for m in results['test_rmse']) else 'FAIL'}] MAE about 20 and RMSE about 25")
print(f"  [{'PASS' if best['Ridge'][0] == 0.01 and best['Lasso'][0] == 0.1 else 'FAIL'}] Ridge best alpha {best['Ridge'][0]} (expected 0.01), Lasso best alpha {best['Lasso'][0]} (expected 0.1)")
print(f"  [{'PASS' if set(zero) == {'tenure_months', 'hours_watched_per_week', 'channels_watched'} else 'FAIL'}] Lasso zeros are tenure_months, hours_watched_per_week, channels_watched")
print(f"  [{'PASS' if abs(lin_std - 1.95) < 0.4 and abs(ridge_std - 0.90) < 0.3 and ridge_std < lin_std else 'FAIL'}] stability: linear {lin_std:.2f} (about 1.95), Ridge {ridge_std:.2f} (about 0.90), Ridge clearly smaller")
