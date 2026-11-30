"""audit_raw.py -- Part A, task A2: audit the RAW subscribers and recharges tables.
Run from the project folder:  python audit_raw.py
This script only READS the raw files. It never changes them."""

import pandas as pd

# ---- 1. Load the two raw files exactly as they are ----------------------
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")


def describe_table(name, df):
    """Print shape, data types and missing values for one table."""
    print("=" * 70)
    print(f"TABLE: {name}")
    print("=" * 70)
    print(f"Shape (rows, columns): {df.shape}")
    print()
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
    })
    print(report.to_string())
    print()


describe_table("subscribers.csv", subs)
describe_table("recharges.csv", rech)

# ---- 2. Key figures that the brief asks us to report ---------------------
print("=" * 70)
print("KEY AUDIT FIGURES")
print("=" * 70)

# subscribers
age_num = pd.to_numeric(subs["age"], errors="coerce")
print("--- subscribers ---")
print("rows:                          ", len(subs))
print("exact duplicate rows:          ", int(subs.duplicated().sum()))
print("distinct subscriber_id:        ", subs["subscriber_id"].nunique())
print("blank age:                     ", int(subs["age"].isna().sum()))
print("age outside 10-100:            ", int(((age_num < 10) | (age_num > 100)).sum()))
print("blank payment_mode:            ", int(subs["payment_mode"].isna().sum()))
print("distinct raw city spellings:   ", subs["city"].nunique())
print("distinct raw auto_renew values:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr: ", int(subs["next_cycle_recharge_inr"].isna().sum()))

# recharges
amount_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
not_plain = amount_num.isna() & rech["amount_inr"].notna()
print("--- recharges ---")
print("rows:                          ", len(rech))
print("exact duplicate rows:          ", int(rech.duplicated().sum()))
print("distinct recharge_id:          ", rech["recharge_id"].nunique())
print("amount_inr not plain numbers:  ", int(not_plain.sum()))
print("distinct raw status spellings: ", rech["status"].nunique())
orphans = ~rech["subscriber_id"].isin(subs["subscriber_id"])
print("subscriber_id not in subscribers:", int(orphans.sum()))
