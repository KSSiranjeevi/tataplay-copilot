"""tuning.py -- shared tuning code for Part B (tasks B5, B6 and B7).
Two grid searches, both on the TRAINING rows only, with 5-fold stratified cross-validation."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_preprocessor

N_JOBS = -1     # use all CPU cores; if you ever see a multiprocessing error, change this to 1

LR_GRID = {"model__C": [0.01, 0.1, 1, 10, 100]}
RF_GRID = {"model__n_estimators": [50, 100, 150],
           "model__max_depth": [3, 4, 5, 6, 8],
           "model__max_features": [3, 4, 5]}


def make_pipeline(model):
    return Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("model", model)])


def tune_models(X_train, y_train):
    """Return (logistic_search, forest_search): fitted GridSearchCV objects (scoring = F1)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_search = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000)), LR_GRID,
                             cv=cv, scoring="f1", n_jobs=N_JOBS)
    rf_search = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=42)), RF_GRID,
                             cv=cv, scoring="f1", n_jobs=N_JOBS)
    lr_search.fit(X_train, y_train)
    rf_search.fit(X_train, y_train)
    return lr_search, rf_search


# ---------------- cost-based alert threshold (used by B6 and B7) ----------------
COST_MISSED = 1200      # INR lost for each churner we fail to flag
COST_NEEDLESS = 300     # INR spent on each retention offer given to someone who would have stayed
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.10, 0.9001, 0.05)]    # 0.10, 0.15, ..., 0.90


def confusion_counts(y_true, predicted):
    """Return (true negatives, false positives, false negatives, true positives)."""
    y_true = np.asarray(y_true)
    predicted = np.asarray(predicted)
    tn = int(((y_true == 0) & (predicted == 0)).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    fn = int(((y_true == 1) & (predicted == 0)).sum())
    tp = int(((y_true == 1) & (predicted == 1)).sum())
    return tn, fp, fn, tp


def total_cost(y_true, predicted):
    """1,200 x missed churners + 300 x needless offers."""
    _, fp, fn, _ = confusion_counts(y_true, predicted)
    return COST_MISSED * fn + COST_NEEDLESS * fp


def cost_curve(y_true, churn_probability):
    """Cost of every threshold in THRESHOLDS. A subscriber is flagged when probability >= threshold."""
    return [total_cost(y_true, (np.asarray(churn_probability) >= t).astype(int)) for t in THRESHOLDS]


def cheapest_threshold(y_true, churn_probability):
    """Return (best_threshold, its_cost, all_costs). If two thresholds tie, the lower one is taken."""
    costs = cost_curve(y_true, churn_probability)
    best = int(np.argmin(costs))
    return THRESHOLDS[best], costs[best], costs
