"""b4_baselines.py -- Part B, task B4: baseline, simple models and overfitting.
Run from the project folder:  python b4_baselines.py
Everything is fitted on the TRAINING rows and scored on the VALIDATION rows. The test set is not touched."""

import os
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features,
                      make_preprocessor, make_splits)


def check_close(label, actual, expected, tol):
    ok = abs(actual - expected) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {actual:.3f} (expected about {expected} +/- {tol})")


subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
table = build_features(subs, rech)
train, val, test = make_splits(table)
cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
X_train, y_train = train[cols], train[TARGET]
X_val, y_val = val[cols], val[TARGET]


def pipeline(model):
    """Preprocessing + model in one object, so preprocessing is always fitted on training rows only."""
    return Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("model", model)])


# ---------------- 1. Majority-class baseline: always predict "stays" ----------------
base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
p = base.predict(X_val)
base_acc, base_f1 = accuracy_score(y_val, p), f1_score(y_val, p, zero_division=0)
print("1. Majority-class baseline (always 'stays'), validation set")
print(f"   accuracy {base_acc:.3f}   churn-class F1 {base_f1:.3f}")

# ---------------- 2. Logistic regression ----------------
logreg = pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
p = logreg.predict(X_val)
lr = dict(acc=accuracy_score(y_val, p), prec=precision_score(y_val, p),
          rec=recall_score(y_val, p), f1=f1_score(y_val, p))
print("\n2. Logistic regression, validation set (churn class)")
print(f"   accuracy {lr['acc']:.3f}   precision {lr['prec']:.3f}   recall {lr['rec']:.3f}   F1 {lr['f1']:.3f}")

# ---------------- 3. Unrestricted tree and default random forest ----------------
print("\n3. Training accuracy vs validation F1 (churn class)")
rows = []
for name, model in [("Decision tree (no limit)", DecisionTreeClassifier(random_state=42)),
                    ("Random forest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=42))]:
    fitted = pipeline(model).fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, fitted.predict(X_train))
    va_f1 = f1_score(y_val, fitted.predict(X_val))
    rows.append((name, tr_acc, va_f1))
    print(f"   {name:<27} training accuracy {tr_acc:.3f}   validation F1 {va_f1:.3f}")

# ---------------- 4. Sweep the tree depth from 1 to 10 ----------------
print("\n4. Decision-tree depth sweep")
print("   max_depth  training_accuracy  validation_F1")
sweep = []
for depth in range(1, 11):
    fitted = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, fitted.predict(X_train))
    va_f1 = f1_score(y_val, fitted.predict(X_val))
    sweep.append((depth, tr_acc, va_f1))
    print(f"   {depth:>9}  {tr_acc:>17.3f}  {va_f1:>13.3f}")
best_depth = max(sweep, key=lambda r: r[2])
print(f"   best validation F1: depth {best_depth[0]} ({best_depth[2]:.3f})")

# ---------------- Checks against the brief's reference numbers ----------------
print("\nChecks")
check_close("baseline accuracy", base_acc, 0.785, 0.03)
check_close("baseline F1", base_f1, 0.0, 0.001)
check_close("logistic accuracy", lr["acc"], 0.833, 0.03)
check_close("logistic precision", lr["prec"], 0.646, 0.03)
check_close("logistic recall", lr["rec"], 0.495, 0.03)
check_close("logistic F1", lr["f1"], 0.560, 0.03)
check_close("tree training accuracy", rows[0][1], 1.000, 0.001)
check_close("forest training accuracy", rows[1][1], 1.000, 0.001)
check_close("tree validation F1", rows[0][2], 0.46, 0.03)
check_close("forest validation F1", rows[1][2], 0.51, 0.03)
check_close("depth 1 training accuracy", sweep[0][1], 0.815, 0.03)
check_close("depth 10 training accuracy", sweep[9][1], 0.957, 0.03)
check_close("best validation F1 (depth 6 or 5-7)", best_depth[2], 0.545, 0.03)
print(f"  [{'PASS' if 5 <= best_depth[0] <= 7 else 'FAIL'}] best depth is between 5 and 7: {best_depth[0]}")
check_close("depth 10 validation F1", sweep[9][2], 0.44, 0.03)
