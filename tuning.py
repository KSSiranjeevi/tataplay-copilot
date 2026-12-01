"""tuning.py -- shared tuning code for Part B (tasks B5, B6 and B7).
Two grid searches, both on the TRAINING rows only, with 5-fold stratified cross-validation."""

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
