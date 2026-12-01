"""b5_tuning.py -- Part B, task B5: tune with cross-validation.
Run from the project folder:  python b5_tuning.py     (takes a few minutes: 250 model fits)
Both grid searches use the TRAINING rows only. Validation and test rows are not used here."""

import os
import time
import pandas as pd

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features, make_splits
from tuning import LR_GRID, RF_GRID, tune_models


def check_close(label, actual, expected, tol):
    ok = abs(actual - expected) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {actual:.3f} (expected about {expected} +/- {tol})")


def summarise(name, search, n_folds=5):
    """Print the grid size, number of fits, best parameters, best mean CV F1 and its std."""
    n_combos = len(search.cv_results_["params"])
    best = search.best_index_
    mean_f1 = search.cv_results_["mean_test_score"][best]
    std_f1 = search.cv_results_["std_test_score"][best]
    print(f"\n{name}")
    print(f"  combinations: {n_combos}   model fits: {n_combos} x {n_folds} folds = {n_combos * n_folds}")
    print(f"  best parameters: {search.best_params_}")
    print(f"  best mean CV F1: {mean_f1:.3f}   standard deviation across folds: {std_f1:.3f}")
    return n_combos, mean_f1, std_f1


if __name__ == "__main__":
    subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
    rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
    train, val, test = make_splits(build_features(subs, rech))
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    print("B5 -- tuning on the 1,440 training rows only (5-fold stratified cross-validation, scoring = F1)")
    start = time.time()
    lr_search, rf_search = tune_models(train[cols], train[TARGET])
    print(f"Finished in {time.time() - start:.0f} seconds.")

    lr_n, lr_f1, lr_std = summarise("Logistic regression", lr_search)
    rf_n, rf_f1, rf_std = summarise("Random forest", rf_search)

    print("\nLogistic regression: mean CV F1 for every C")
    for params, score in zip(lr_search.cv_results_["params"], lr_search.cv_results_["mean_test_score"]):
        print(f"  C = {params['model__C']:<6}  F1 {score:.3f}")

    print("\nChecks against the brief's reference numbers")
    print(f"  [{'PASS' if rf_n == 45 else 'FAIL'}] random-forest combinations: {rf_n} (expected 45)")
    print(f"  [{'PASS' if rf_n * 5 == 225 else 'FAIL'}] random-forest model fits: {rf_n * 5} (expected 225)")
    check_close("logistic best CV F1", lr_f1, 0.507, 0.03)
    check_close("logistic CV F1 std", lr_std, 0.035, 0.03)
    check_close("forest best CV F1", rf_f1, 0.434, 0.03)
    check_close("forest CV F1 std", rf_std, 0.060, 0.03)
    print("  Brief's reference parameters: logistic C=100; forest max_depth=8, max_features=5, n_estimators=100")
    print("  (the exact parameter sets may differ slightly)")
