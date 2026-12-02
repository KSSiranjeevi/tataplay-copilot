"""c2_segments.py -- Part C, task C2: profile, name and assign segments (K = 4).
Run from the project folder:  python c2_segments.py
The churn label is used ONLY to describe the segments afterwards, never to build them."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

K = 4                                   # chosen in C1
SEGMENT_COLUMNS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))

# ---------------- fit exactly as in C1 ----------------
scaler = StandardScaler().fit(subs[SEGMENT_COLUMNS])
X = scaler.transform(subs[SEGMENT_COLUMNS])
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
subs["segment_id"] = kmeans.labels_

# ---------------- profile each segment ----------------
profile = subs.groupby("segment_id").agg(
    size=("segment_id", "size"),
    mean_tenure_months=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

# ---------------- name the segments WITHOUT relying on the cluster numbers ----------------
premium_id = profile["mean_monthly_recharge_inr"].idxmax()      # highest mean monthly recharge
at_risk_id = profile["churn_rate"].idxmax()                      # highest churn rate
if premium_id == at_risk_id:
    raise ValueError("Premium and At-Risk fell on the same segment; the naming rule needs a second look.")
others = profile.drop(index=[premium_id, at_risk_id])
engaged_id = others["mean_weekly_hours"].idxmax()                # of the other two: more viewing hours
light_id = others["mean_weekly_hours"].idxmin()                  # of the other two: fewer viewing hours

names = {
    premium_id: "Premium Heavy Viewers",
    at_risk_id: "At-Risk Newcomers",
    engaged_id: "Loyal Engaged Regulars",
    light_id: "Low-Spend Light Viewers",
}
actions = {
    "Premium Heavy Viewers": "Protect and reward: early-renewal perks and a named contact; do not discount.",
    "At-Risk Newcomers": "Act first: onboarding call and a retention offer in the first months.",
    "Loyal Engaged Regulars": "Keep them engaged: personalised content and a gentle upgrade path.",
    "Low-Spend Light Viewers": "Low-cost nudges: viewing recommendations and value packs to raise usage.",
}
profile["segment_name"] = profile.index.map(names)
subs["segment_name"] = subs["segment_id"].map(names)

pd.set_option("display.width", 200)
print("Segment profile (cluster numbers are only labels; they have no order)")
print(profile.round(2).to_string())
print("\nRecommended actions")
for seg_id, row in profile.iterrows():
    print(f"  segment {seg_id} - {row['segment_name']}: {actions[row['segment_name']]}")

# ---------------- assign a NEW subscriber by hand ----------------
new = pd.DataFrame([[4, 15, 520]], columns=SEGMENT_COLUMNS)        # tenure 4 months, 15 h/week, INR 520
print("\nNew subscriber: tenure 4 months, 15 hours per week, monthly recharge INR 520")
# step 1: scale it with the FITTED scaler, written out by hand: (value - mean) / standard deviation
by_hand = (new.to_numpy()[0] - scaler.mean_) / scaler.scale_
print("  scaled by hand        :", np.round(by_hand, 3))
print("  scaled by the scaler  :", np.round(scaler.transform(new)[0], 3))
# step 2: Euclidean distance to every centroid: square root of the sum of squared differences
distances = np.sqrt(((kmeans.cluster_centers_ - by_hand) ** 2).sum(axis=1))
for seg_id, dist in enumerate(distances):
    print(f"  distance to segment {seg_id} ({names[seg_id]}): {dist:.3f}")
nearest = int(np.argmin(distances))
second = float(np.sort(distances)[1])
predicted = int(kmeans.predict(scaler.transform(new))[0])
print(f"  nearest centroid by hand: segment {nearest} ({names[nearest]}), distance {distances[nearest]:.3f}; next nearest {second:.3f}")
print(f"  kmeans.predict says     : segment {predicted}  -> agrees: {nearest == predicted}")

# ---------------- write outputs/segments.csv ----------------
os.makedirs("outputs", exist_ok=True)
out = subs[["subscriber_id", "segment_id", "segment_name"]]
out.to_csv(os.path.join("outputs", "segments.csv"), index=False)
check = pd.read_csv(os.path.join("outputs", "segments.csv"))
print(f"\nWrote outputs/segments.csv: {len(check)} rows, columns {list(check.columns)}")

# ---------------- checks against the brief ----------------
def close(a, b, pct):
    return abs(a - b) <= pct * b

print("\nChecks against the brief (reference for K=4)")
sizes = sorted(profile["size"].tolist())
print(f"  [{'PASS' if all(close(a, b, 0.05) for a, b in zip(sizes, [480, 543, 593, 784])) else 'FAIL'}] segment sizes {sizes} (about 480 / 543 / 593 / 784)")
ar, pr = profile.loc[at_risk_id], profile.loc[premium_id]
print(f"  [{'PASS' if close(ar['size'], 784, 0.05) and abs(ar['mean_tenure_months'] - 6.3) < 0.5 and abs(ar['churn_rate'] - 0.33) < 0.03 else 'FAIL'}] At-Risk: size {ar['size']}, tenure {ar['mean_tenure_months']:.1f}, churn {ar['churn_rate']:.0%} (about 784 / 6.3 / 33%)")
print(f"  [{'PASS' if close(pr['size'], 480, 0.05) and abs(pr['mean_monthly_recharge_inr'] - 942) < 40 and abs(pr['churn_rate'] - 0.11) < 0.03 else 'FAIL'}] Premium: size {pr['size']}, recharge {pr['mean_monthly_recharge_inr']:.0f}, churn {pr['churn_rate']:.0%} (about 480 / 942 / 11%)")
print(f"  [{'PASS' if nearest == at_risk_id and abs(distances[nearest] - 0.15) < 0.05 and abs(second - 1.7) < 0.2 else 'FAIL'}] new subscriber is nearest to At-Risk (0.15, next about 1.7)")
print(f"  [{'PASS' if nearest == predicted else 'FAIL'}] hand computation agrees with kmeans.predict")
print(f"  [{'PASS' if len(check) == 2400 and list(check.columns) == ['subscriber_id', 'segment_id', 'segment_name'] else 'FAIL'}] segments.csv has 2,400 rows and the stated columns")
