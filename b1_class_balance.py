"""b1_class_balance.py -- Part B, task B1: report the class balance of the target column.
Run from the project folder:  python b1_class_balance.py
Reads data/clean/subscribers.csv (made in Part A). Changes nothing."""

import os
import pandas as pd

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))

counts = subs["churned"].value_counts().sort_index()      # 0 = stayed, 1 = churned
total = len(subs)
churners = int(counts[1])
stayers = int(counts[0])

print("Target column: churned  (1 = cancelled in April 2026, 0 = stayed)")
print(f"Total subscribers: {total}")
print(f"Stayed  (0): {stayers}  ({stayers / total * 100:.2f}%)")
print(f"Churned (1): {churners}  ({churners / total * 100:.2f}%)")
print(f"Churn rate: {churners} of {total} = {churners / total * 100:.2f}%")

# Checks against the brief's reference numbers
def check(label, actual, expected):
    print(f"  [{'PASS' if actual == expected else 'FAIL'}] {label}: {actual} (expected {expected})")

print("\nChecks:")
check("total subscribers", total, 2400)
check("churners", churners, 514)
check("churn percent", round(churners / total * 100, 2), 21.42)
check("only values 0 and 1 in target", sorted(subs["churned"].unique().tolist()), [0, 1])
