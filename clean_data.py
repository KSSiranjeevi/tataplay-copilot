"""clean_data.py -- Part A: clean the raw tables.
Run from the project folder:  python clean_data.py
Step A3 (this version): clean subscribers. Step A4 will add recharges.
Rule from the brief: do NOT fill missing values here. Blank stays blank."""

import os
import pandas as pd

RAW = os.path.join("data", "raw")
CLEAN = os.path.join("data", "clean")
os.makedirs(CLEAN, exist_ok=True)

# Every spelling we expect to see, written in lower case with no extra spaces.
# The brief's mappings: Bangalore->Bengaluru, Bombay->Mumbai, Madras->Chennai,
# Calcutta->Kolkata, New Delhi->Delhi, Hyd->Hyderabad.
CITY_MAP = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
AUTO_RENEW_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def clean_subscribers(raw):
    """Return (clean_table, change_log) for the subscribers table."""
    log = {}
    df = raw.copy()

    # Rule 1: remove exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates()
    log["duplicate rows removed"] = before - len(df)

    # Rule 2: standardise city (trim spaces, ignore case, map old names).
    city_key = df["city"].str.strip().str.lower()
    unknown = sorted(set(city_key.dropna()) - set(CITY_MAP))
    if unknown:                      # safety check: stop if a new spelling appears
        raise ValueError(f"Unmapped city spellings: {unknown}")
    new_city = city_key.map(CITY_MAP)
    log["city values changed"] = int((new_city != df["city"]).sum())
    df["city"] = new_city

    # Rule 3: standardise auto_renew to Yes / No.
    ar_key = df["auto_renew"].str.strip().str.lower()
    unknown = sorted(set(ar_key.dropna()) - set(AUTO_RENEW_MAP))
    if unknown:
        raise ValueError(f"Unmapped auto_renew spellings: {unknown}")
    new_ar = ar_key.map(AUTO_RENEW_MAP)
    log["auto_renew values changed"] = int((new_ar != df["auto_renew"]).sum())
    df["auto_renew"] = new_ar

    # Rule 4: ages outside 10-100 become missing (blank). Nothing else is filled.
    bad_age = (df["age"] < 10) | (df["age"] > 100)
    log["impossible ages set to missing"] = int(bad_age.sum())
    df.loc[bad_age, "age"] = float("nan")

    return df.reset_index(drop=True), log


def check(label, actual, expected):
    """Print PASS or FAIL when comparing with the brief's reference number."""
    print(f"  [{'PASS' if actual == expected else 'FAIL'}] {label}: {actual} (expected {expected})")


if __name__ == "__main__":
    subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
    subs, log = clean_subscribers(subs_raw)

    print("A3 -- changes made to subscribers:")
    for rule, count in log.items():
        print(f"  {rule}: {count}")

    print("\nA3 -- checks against the brief's reference numbers:")
    check("rows", len(subs), 2400)
    check("distinct cities", subs["city"].nunique(), 7)
    cities = subs["city"].value_counts().to_dict()
    check("city counts", cities,
          {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386,
           "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
    check("auto_renew counts", subs["auto_renew"].value_counts().to_dict(),
          {"No": 1355, "Yes": 1045})
    check("missing age", int(subs["age"].isna().sum()), 104)
    check("missing payment_mode", int(subs["payment_mode"].isna().sum()), 114)
    check("churned subscribers", int(subs["churned"].sum()), 514)
    check("churn percent", round(subs["churned"].mean() * 100, 2), 21.42)

    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    print("\nSaved data/clean/subscribers.csv")
