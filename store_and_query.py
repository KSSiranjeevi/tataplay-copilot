"""store_and_query.py -- Part A, task A5: store the clean tables in SQLite and run Q1-Q4.
Run from the project folder:  python store_and_query.py
Needs: data/clean/*.csv (made by clean_data.py) and sql/queries.sql."""

import os
import re
import sqlite3
import pandas as pd

CLEAN = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def check(label, actual, expected):
    print(f"  [{'PASS' if actual == expected else 'FAIL'}] {label}: {actual} (expected {expected})")


def load_queries(path):
    """Read queries.sql and return {'Q1': 'SELECT ...', 'Q2': ...}."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- (Q\d) --.*$", text, flags=re.MULTILINE)
    # parts = [header, 'Q1', body1, 'Q2', body2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


# ---------------- 1. Write the three clean tables into the database ----------------
os.makedirs("data", exist_ok=True)
con = sqlite3.connect(DB_PATH)
print("SQLite version:", sqlite3.sqlite_version, "(window functions need 3.25 or newer)")
for table in ["subscribers", "recharges", "plans"]:
    df = pd.read_csv(os.path.join(CLEAN, f"{table}.csv"))
    df.to_sql(table, con, if_exists="replace", index=False)
    print(f"Wrote table {table}: {len(df)} rows")

queries = load_queries(SQL_PATH)
print("Queries found in sql/queries.sql:", list(queries))

# ---------------- Q1: revenue by plan ----------------
q1 = pd.read_sql_query(queries["Q1"], con)
print("\nQ1 -- revenue by plan")
print(q1.to_string(index=False))
ok = pd.read_sql_query("SELECT r.amount_inr, s.plan_id FROM recharges r "
                       "JOIN subscribers s ON r.subscriber_id = s.subscriber_id "
                       "WHERE r.status = 'success'", con)
plans = pd.read_csv(os.path.join(CLEAN, "plans.csv"))
ok = ok.merge(plans[["plan_id", "plan_name"]], on="plan_id")
by_plan = ok.groupby("plan_name")["amount_inr"].agg(["sum", "mean"])     # pandas groupby cross-check
sql_row = q1[q1["plan_name"] == "Premium"].iloc[0]
check("Premium revenue and average: SQL vs pandas groupby",
      (int(sql_row["revenue_inr"]), float(round(sql_row["avg_amount_inr"], 2))),
      (int(by_plan.loc["Premium", "sum"]), float(round(by_plan.loc["Premium", "mean"], 2))))
check("Premium row", (int(sql_row["revenue_inr"]), float(sql_row["avg_amount_inr"]), int(sql_row["subscribers"])),
      (1471199, 860.35, 339))
check("number of plans", len(q1), 6)

# ---------------- Q2: never successfully recharged ----------------
q2 = pd.read_sql_query(queries["Q2"], con)
print("\nQ2 -- subscribers who never successfully recharged")
print(q2.head().to_string(index=False), "\n...")
check("subscribers", len(q2), 76)
check("of them tenure_months = 0", int((q2["tenure_months"] == 0).sum()), 68)

# ---------------- Q3: ranking within a city ----------------
q3 = pd.read_sql_query(queries["Q3"], con)
print("\nQ3 -- Kolkata, first four rows")
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))
rank1 = q3[q3["rank_no"] == 1].groupby("city").size().to_dict()
print("subscribers with RANK() = 1 per city:", rank1)
check("RANK()=1 per city", rank1,
      {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4})
row1 = q3[q3["row_no"] == 1].groupby("city").size().to_dict()
check("ROW_NUMBER()=1 is exactly 1 per city", set(row1.values()), {1})

# ---------------- Q4: running total ----------------
q4 = pd.read_sql_query(queries["Q4"], con)
print("\nQ4 -- running total for TP00010")
print(q4.to_string(index=False))
check("rows", len(q4), 5)
check("final running total", int(q4["running_total_inr"].iloc[-1]), 2490)

con.close()
print("\nDatabase saved at", DB_PATH)
