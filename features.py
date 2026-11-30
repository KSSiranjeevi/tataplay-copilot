"""features.py -- shared feature code for Parts B, C and D.
Part B builds the modelling table with it; Part D's copilot re-uses the SAME function
so that a subscriber is described identically at training time and at scoring time."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AS_OF = pd.Timestamp("2026-03-31")      # the observation window ends here

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]

# Columns that do NOT exist at prediction time (see the data dictionary's "Known when"):
LEAKY_NUMERIC = ["next_cycle_recharge_inr"]       # known only after the next cycle completes
LEAKY_CATEGORICAL = ["closure_request_logged"]    # recorded while the subscriber is leaving
TARGET = "churned"


def build_recharge_features(rech, as_of=AS_OF):
    """One row per subscriber that has recharge rows: n_success_6m, n_failed_6m, recency_days."""
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    window_start = as_of - pd.DateOffset(months=6)
    rech = rech[(rech["recharge_date"] > window_start) & (rech["recharge_date"] <= as_of)]

    ok = rech[rech["status"] == "success"]
    failed = rech[rech["status"] == "failed"]
    out = pd.DataFrame({"n_success_6m": ok.groupby("subscriber_id").size(),
                        "n_failed_6m": failed.groupby("subscriber_id").size()})
    last_ok = ok.groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (as_of - last_ok).dt.days
    return out


def build_features(subs, rech, as_of=AS_OF):
    """Return the subscribers table with the three recharge features added.
    No recharge rows -> 0 successes and 0 failures. No success at all -> recency_days stays missing."""
    feats = build_recharge_features(rech, as_of)
    table = subs.merge(feats, left_on="subscriber_id", right_index=True, how="left")
    table["n_success_6m"] = table["n_success_6m"].fillna(0).astype(int)
    table["n_failed_6m"] = table["n_failed_6m"].fillna(0).astype(int)
    return table


def make_splits(table):
    """Three-way split exactly as the brief says. Returns (train, validation, test) tables.
    1) hold out 20% as TEST; 2) split the rest 75% train / 25% validation."""
    rest, test = train_test_split(table, test_size=0.2, stratify=table[TARGET], random_state=42)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=42)
    return train, val, test


def make_preprocessor(numeric_cols, categorical_cols):
    """Numeric: median imputer then scaler. Categorical: most-frequent imputer then one-hot."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, list(numeric_cols)),
                              ("cat", categorical, list(categorical_cols))])
