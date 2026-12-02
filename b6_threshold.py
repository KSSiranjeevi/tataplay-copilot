"""b6_threshold.py -- Part B, task B6: choose the alert threshold by cost, then use the TEST set once.
Run from the project folder:  python b6_threshold.py     (about as slow as b5_tuning.py)

Order of use:  1) train rows  -> tuning and fitting
               2) validation rows -> probabilities, cost curve, cheapest threshold, model choice
               3) test rows  -> ONE evaluation, after the threshold and the model are already fixed."""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features, make_splits
from tuning import (COST_MISSED, COST_NEEDLESS, THRESHOLDS, cheapest_threshold, confusion_counts,
                    cost_curve, total_cost, tune_models)


def within(actual, expected, pct=0.15):
    return abs(actual - expected) <= pct * expected


subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
train, val, test = make_splits(build_features(subs, rech))
cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------- 1. Tune on the training rows ----------------
lr_search, rf_search = tune_models(train[cols], train[TARGET])
models = {"Logistic regression": lr_search.best_estimator_, "Random forest": rf_search.best_estimator_}

# ---------------- 2. Validation set: cost curve and cheapest threshold ----------------
print("B6 -- validation cost (INR) for every threshold")
curves, chosen = {}, {}
for name, model in models.items():
    proba_val = model.predict_proba(val[cols])[:, 1]
    best_t, best_cost, costs = cheapest_threshold(val[TARGET], proba_val)
    curves[name] = costs
    chosen[name] = (best_t, best_cost)
table = pd.DataFrame({"threshold": THRESHOLDS, **curves})
print(table.to_string(index=False))
print()
for name, (t, c) in chosen.items():
    print(f"  {name:<20} cheapest validation threshold {t:.2f}   validation cost INR {c:,}")

# Model choice uses the VALIDATION cost only (never the test result).
selected = min(chosen, key=lambda n: chosen[n][1])
print(f"\nSelected model (lowest validation cost): {selected}")

# ---------------- 3. Test set: used ONCE, with the thresholds already fixed ----------------
y_test = test[TARGET].to_numpy()
no_action = COST_MISSED * int(y_test.sum())
offer_all = COST_NEEDLESS * int((y_test == 0).sum())
print("\nB6 -- test set (480 subscribers), thresholds fixed from validation")
print(f"  Reference policy 'no action'        : INR {no_action:,}")
print(f"  Reference policy 'offer everybody'  : INR {offer_all:,}")
results = {}
for name, model in models.items():
    t = chosen[name][0]
    pred = (model.predict_proba(test[cols])[:, 1] >= t).astype(int)
    tn, fp, fn, tp = confusion_counts(y_test, pred)
    results[name] = dict(tn=tn, fp=fp, fn=fn, tp=tp,
                         precision=precision_score(y_test, pred), recall=recall_score(y_test, pred),
                         f1=f1_score(y_test, pred), cost=total_cost(y_test, pred))
    r = results[name]
    print(f"\n  {name} (threshold {t:.2f})")
    print(f"    TN {tn}  FP {fp}  FN {fn}  TP {tp}")
    print(f"    precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  cost INR {r['cost']:,}"
          f"  ({r['cost'] / no_action * 100:.0f}% of no-action)")

# ---------------- Checks ----------------
print("\nChecks against the brief")
print(f"  [{'PASS' if no_action == 123600 else 'FAIL'}] no-action cost: {no_action:,} (expected 123,600)")
print(f"  [{'PASS' if offer_all == 113100 else 'FAIL'}] offer-everybody cost: {offer_all:,} (expected 113,100)")
rf_t, rf_c = chosen["Random forest"]
lr_t, lr_c = chosen["Logistic regression"]
print(f"  [{'PASS' if abs(rf_t - 0.30) <= 0.10 + 1e-9 else 'FAIL'}] forest threshold {rf_t:.2f} (reference 0.30 +/- 0.10)")
print(f"  [{'PASS' if abs(lr_t - 0.20) <= 0.10 + 1e-9 else 'FAIL'}] logistic threshold {lr_t:.2f} (reference 0.20 +/- 0.10)")
print(f"  [{'PASS' if abs(rf_c - 51900) <= 5000 else 'FAIL'}] forest validation cost {rf_c:,} (reference 51,900 +/- 5,000)")
print(f"  [{'PASS' if abs(lr_c - 56400) <= 5000 else 'FAIL'}] logistic validation cost {lr_c:,} (reference 56,400 +/- 5,000)")
for name, ref in [("Random forest", (311, 66, 29, 74)), ("Logistic regression", (275, 102, 17, 86))]:
    r = results[name]
    ok = all(within(a, e) for a, e in zip((r["tn"], r["fp"], r["fn"], r["tp"]), ref))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} test counts {r['tn']}/{r['fp']}/{r['fn']}/{r['tp']} (reference {'/'.join(map(str, ref))}, +/-15%)")

s = results[selected]
print(f"\nBars for the SELECTED model ({selected}) on the test set:")
print(f"  [{'PASS' if s['cost'] <= 0.60 * no_action else 'FAIL'}] cost {s['cost']:,} <= 60% of no-action ({0.60 * no_action:,.0f})")
print(f"  [{'PASS' if s['recall'] >= 0.55 else 'FAIL'}] recall {s['recall']:.3f} >= 0.55")
print(f"  [{'PASS' if s['f1'] >= 0.50 else 'FAIL'}] F1 {s['f1']:.3f} >= 0.50")
