"""b2_split_and_leakage.py -- Part B, task B2: modelling table, three-way split, leakage experiment.
Run from the project folder:  python b2_split_and_leakage.py"""

import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from features import (CATEGORICAL_FEATURES, LEAKY_CATEGORICAL, LEAKY_NUMERIC, NUMERIC_FEATURES,
                      TARGET, build_features, make_preprocessor, make_splits)


def check(label, actual, expected):
    print(f"  [{'PASS' if actual == expected else 'FAIL'}] {label}: {actual} (expected {expected})")


def check_close(label, actual, expected, tol):
    ok = abs(actual - expected) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {actual:.3f} (expected about {expected} +/- {tol})")


# ---------------- (a) the modelling table ----------------
subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
table = build_features(subs, rech)

print("(a) Modelling table")
print("  rows:", len(table))
print("  numeric features   :", len(NUMERIC_FEATURES), NUMERIC_FEATURES)
print("  categorical features:", len(CATEGORICAL_FEATURES), CATEGORICAL_FEATURES)
check("recency_days missing", int(table["recency_days"].isna().sum()), 76)
check("number of numeric features", len(NUMERIC_FEATURES), 12)
check("number of categorical features", len(CATEGORICAL_FEATURES), 4)

# ---------------- (b) three-way split ----------------
train, val, test = make_splits(table)
print("\n(b) Split (rows / churners)")
for name, part in [("train", train), ("validation", val), ("test", test)]:
    print(f"  {name:<10}: {len(part)} rows, {int(part[TARGET].sum())} churners")
check("split sizes", (len(train), len(val), len(test)), (1440, 480, 480))
check("churners", (int(train[TARGET].sum()), int(val[TARGET].sum()), int(test[TARGET].sum())), (308, 103, 103))

# ---------------- (c) the leakage experiment ----------------
def fit_and_score(numeric_cols, categorical_cols):
    """Train a random forest on the training rows, score it on the validation rows."""
    model = Pipeline([
        ("prep", make_preprocessor(numeric_cols, categorical_cols)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    cols = list(numeric_cols) + list(categorical_cols)
    model.fit(train[cols], train[TARGET])
    pred = model.predict(val[cols])
    return accuracy_score(val[TARGET], pred), f1_score(val[TARGET], pred)   # F1 of the churn class (1)

acc_leak, f1_leak = fit_and_score(NUMERIC_FEATURES + LEAKY_NUMERIC, CATEGORICAL_FEATURES + LEAKY_CATEGORICAL)
acc_clean, f1_clean = fit_and_score(NUMERIC_FEATURES, CATEGORICAL_FEATURES)

print("\n(c) Leakage experiment (random forest, validation set)")
print("  Columns not available at prediction time:", LEAKY_CATEGORICAL + LEAKY_NUMERIC)
print(f"  WITH those columns    : accuracy {acc_leak:.3f}   churn-class F1 {f1_leak:.3f}")
print(f"  WITHOUT those columns : accuracy {acc_clean:.3f}   churn-class F1 {f1_clean:.3f}")
check_close("with leakage, accuracy", acc_leak, 0.983, 0.03)
check_close("with leakage, F1", f1_leak, 0.961, 0.03)
check_close("without leakage, accuracy", acc_clean, 0.82, 0.03)
check_close("without leakage, F1", f1_clean, 0.51, 0.03)
