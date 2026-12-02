"""c1_kmeans.py -- Part C, task C1: K-means for K = 2 ... 8 on tenure, weekly hours and monthly recharge.
Run from the project folder:  python c1_kmeans.py
The churn label is NOT used to build segments."""

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_COLUMNS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
print("Subscribers used:", len(subs), "   columns:", SEGMENT_COLUMNS)

# Standardise: every column gets mean 0 and spread 1, so no column dominates just because its numbers are bigger.
X = StandardScaler().fit_transform(subs[SEGMENT_COLUMNS])

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
table = pd.DataFrame(rows)
table["inertia_drop"] = -table["inertia"].diff()          # how much inertia falls when K goes up by one

print("\nK-means results")
print(table.to_string(index=False, formatters={"inertia": "{:.1f}".format, "silhouette": "{:.3f}".format,
                                               "inertia_drop": "{:.1f}".format}, na_rep="-"))

reference = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343),
             6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}
print("\nChecks against the brief (inertia within +/-5%, silhouette within +/-0.03)")
for _, r in table.iterrows():
    k = int(r["K"])
    ref_in, ref_si = reference[k]
    ok = abs(r["inertia"] - ref_in) <= 0.05 * ref_in and abs(r["silhouette"] - ref_si) <= 0.03
    print(f"  [{'PASS' if ok else 'FAIL'}] K={k}: inertia {r['inertia']:.1f} (ref {ref_in}), silhouette {r['silhouette']:.3f} (ref {ref_si})")
print(f"  [{'PASS' if table['inertia'].is_monotonic_decreasing else 'FAIL'}] inertia falls every time K increases")
