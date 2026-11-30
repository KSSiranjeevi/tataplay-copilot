"""b3_preprocessing.py -- Part B, task B3: preprocess without leakage.
Run from the project folder:  python b3_preprocessing.py
The ColumnTransformer is built in features.py (make_preprocessor) and is FITTED ON THE TRAINING ROWS ONLY."""

import os
import numpy as np
import pandas as pd

from features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features,
                      make_preprocessor, make_splits)


def check(label, actual, expected):
    print(f"  [{'PASS' if actual == expected else 'FAIL'}] {label}: {actual} (expected {expected})")


def to_dense(matrix):
    """OneHotEncoder can return a 'sparse' matrix; turn it into a normal table of numbers."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
table = build_features(subs, rech)
train, val, test = make_splits(table)

cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)

# FIT on the training rows only (it learns medians, means, spreads and category lists here) ...
prep.fit(train[cols])
# ... then only TRANSFORM (apply what was learned) to train, validation and test.
X_train = to_dense(prep.transform(train[cols]))
X_val = to_dense(prep.transform(val[cols]))
X_test = to_dense(prep.transform(test[cols]))

num_pipe = prep.named_transformers_["num"]
median_age = num_pipe.named_steps["impute"].statistics_[NUMERIC_FEATURES.index("age")]
scaler_mean_tenure = num_pipe.named_steps["scale"].mean_[NUMERIC_FEATURES.index("tenure_months")]
full_mean_tenure = table["tenure_months"].mean()

print("B3 -- what the preprocessor learned from the 1,440 TRAINING rows")
print("  output columns          :", X_train.shape[1])
print("  median age (imputer)    :", median_age)
print(f"  mean tenure (scaler)    : {scaler_mean_tenure:.2f}   full-data mean: {full_mean_tenure:.2f}")
names = prep.get_feature_names_out()
print("  first 3 output names    :", list(names[:3]))
print("  last 3 output names     :", list(names[-3:]))

print("\nB3 -- missing values left after the transform")
for name, X in [("train", X_train), ("validation", X_val), ("test", X_test)]:
    print(f"  {name:<10}: shape {X.shape}, missing = {int(np.isnan(X).sum())}")

print("\nB3 -- checks against the brief's reference numbers")
check("output columns", X_train.shape[1], 31)
check("learned median age", float(median_age), 38.0)
check("scaler mean tenure", round(float(scaler_mean_tenure), 2), 22.65)
check("full-data mean tenure", round(float(full_mean_tenure), 2), 22.46)
check("no missing value after transform", int(np.isnan(X_train).sum() + np.isnan(X_val).sum() + np.isnan(X_test).sum()), 0)
