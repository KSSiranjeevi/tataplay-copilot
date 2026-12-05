"""copilot.py -- the Retention Copilot (Part D, task 5).
build_brief(subscriber_id) reads facts from SQLite with SQL, re-scores the subscriber with the saved Part B model,
retrieves policy text, asks the (mock) model for a JSON brief and validates it.
Run from the project folder:  python copilot.py"""

import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import llm_client
import mock_llm
import rag
from features import AS_OF, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from llm_client import call_llm

DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
MAX_RETRIES = 2
WINDOW_START = (AS_OF - pd.DateOffset(months=6)).strftime("%Y-%m-%d")      # 2025-09-30: the 6-month window of Part B
WINDOW_END = AS_OF.strftime("%Y-%m-%d")                                      # 2026-03-31


class RetentionBrief(BaseModel):
    """The validated reply: who, which band, what to do, and which policy file says so."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)

# ---- cached inputs (loaded once) ----
_cache = {}


def _load():
    """Load the saved model, the Part B scores and the C2 segments once."""
    if not _cache:
        _cache["model"] = joblib.load(MODEL_PATH)
        _cache["scores"] = pd.read_csv(os.path.join("outputs", "test_scores.csv")).set_index("subscriber_id")
        _cache["segments"] = pd.read_csv(os.path.join("outputs", "segments.csv")).set_index("subscriber_id")
        _cache["policy_files"] = set(rag.load_policies())
    return _cache


def risk_band_for(probability):
    """High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    return "High" if probability >= 0.40 else ("Medium" if probability >= 0.20 else "Low")


def expected_offer(risk_band, tenure_months, failed):
    """The rule of the retention policy (used to check every brief): which offer phrase must appear."""
    if risk_band == "High" and failed >= 3:
        return "auto-renew setup call"
    if risk_band == "High" and tenure_months >= 12:
        return "loyalty discount of 15 percent"
    if risk_band == "High":
        return "free add-on pack for 2 months"
    return "No retention offer applies"


def to_pipeline_input(frame):
    """Make a one-row frame safe for the saved pipeline: numbers as numbers, and a missing category as NaN, not None."""
    frame = frame.copy()
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def read_facts(subscriber_id):
    """(i) With SQL: tenure_months and the failed recharges of the 6-month window, plus the rows needed to build the features."""
    con = sqlite3.connect(DB_PATH)
    try:
        tenure_failed = con.execute(
            """SELECT s.tenure_months,
                      COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date > ? AND r.recharge_date <= ? THEN 1 ELSE 0 END), 0)
               FROM subscribers AS s
               LEFT JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
               WHERE s.subscriber_id = ?
               GROUP BY s.subscriber_id""", (WINDOW_START, WINDOW_END, subscriber_id)).fetchone()
        subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
        rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(subscriber_id,))
    finally:
        con.close()
    if tenure_failed is None:
        raise ValueError(f"{subscriber_id} is not in the database")
    row = build_features(subs, rech)                      # the SAME function as in Part B (features.py)
    tenure, failed = int(tenure_failed[0]), int(tenure_failed[1])
    assert failed == int(row["n_failed_6m"].iloc[0]), "SQL and features.py disagree on the failed recharges"
    return tenure, failed, to_pipeline_input(row)


def facts_message(facts, chunks):
    """FACTS: newline, the facts, a blank line, POLICY CONTEXT: newline, the chunks each preceded by [file name]."""
    lines = (f"subscriber_id: {facts['subscriber_id']}\nrisk_band: {facts['risk_band']}\n"
             f"tenure_months: {facts['tenure_months']}\nfailed_recharges_6m: {facts['failed_recharges_6m']}\n"
             f"segment: {facts['segment']}")
    blocks = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    return f"FACTS:\n{lines}\n\nPOLICY CONTEXT:\n{blocks}"


SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only, with the keys subscriber_id, risk_band, "
          "recommended_action and policy_source. Use only the policy context.")


def consistency_problem(brief, facts, policy_files):
    """Our own checks on a parsed brief; return a text describing the problem, or None when everything is fine."""
    if brief.subscriber_id != facts["subscriber_id"]:
        return f"subscriber_id {brief.subscriber_id} differs from the one sent ({facts['subscriber_id']})"
    if brief.risk_band != facts["risk_band"]:
        return f"risk_band {brief.risk_band} differs from the one sent ({facts['risk_band']})"
    if brief.policy_source not in policy_files:
        return f"policy_source '{brief.policy_source}' is not a real policy file"
    return None


def build_brief(subscriber_id):
    """Build and validate the brief for one subscriber. Returns a dict with the facts, the status and the brief."""
    cache = _load()
    tenure, failed, features_row = read_facts(subscriber_id)                       # (i)
    file_probability = float(cache["scores"].loc[subscriber_id, "churn_probability"])            # (ii)
    rescored = float(cache["model"].predict_proba(features_row)[0, 1])
    assert abs(rescored - file_probability) < 0.00005, \
        f"{subscriber_id}: re-scored {rescored:.6f} differs from the file {file_probability:.6f}"
    facts = {"subscriber_id": subscriber_id, "churn_probability": round(file_probability, 4),
             "risk_band": risk_band_for(file_probability), "tenure_months": tenure,
             "failed_recharges_6m": failed, "segment": cache["segments"].loc[subscriber_id, "segment_name"]}   # (iii)
    query = (f"retention offer for a {facts['risk_band']} risk subscriber with {tenure} months tenure "
             f"and {failed} failed recharges")                                                       # (iv)
    chunks = rag.retrieve(query, 3)
    messages = [{"role": "system", "content": SYSTEM},                                              # (v)
                {"role": "user", "content": facts_message(facts, chunks)}]

    brief, problem = None, None
    for attempt in range(1, MAX_RETRIES + 2):                                                       # (vi)
        reply = call_llm(messages)
        try:
            parsed = parser.parse(reply)
            problem = consistency_problem(parsed, facts, cache["policy_files"])
            if problem is None:
                brief = parsed
                break
        except OutputParserException as e:
            problem = str(e)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {problem}"}]
    return {"facts": facts, "status": "valid" if brief else "manual_review", "attempts": attempt,
            "brief": json.loads(brief.model_dump_json()) if brief else None, "problem": None if brief else problem,
            "sources_retrieved": [c["source"] for c in chunks]}


if __name__ == "__main__":
    priority = pd.read_csv(os.path.join("outputs", "retention_priority.csv"))
    mock_llm.reset()
    llm_client.reset_stats()
    results = [build_brief(s) for s in priority["subscriber_id"]]
    with open(os.path.join("outputs", "retention_briefs.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("subscriber  prob   band    tenure failed  expected offer                      -> action given")
    followed, right_source = 0, 0
    for r in results:
        facts, brief = r["facts"], r["brief"]
        want = expected_offer(facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"])
        ok = bool(brief) and want in brief["recommended_action"]
        followed += ok
        right_source += bool(brief) and brief["policy_source"] == "retention_offers_policy.txt"
        print(f"{facts['subscriber_id']}  {facts['churn_probability']:.4f}  {facts['risk_band']:<6}  {facts['tenure_months']:>5}  "
              f"{facts['failed_recharges_6m']:>5}   {want:<32} -> {brief['recommended_action'] if brief else r['status']}")
    valid = [r for r in results if r["status"] == "valid"]
    print(f"\nValid and consistent briefs: {len(valid)} of {len(results)}")
    print("Per risk band:", dict(Counter(r["facts"]["risk_band"] for r in valid)))
    print("Per recommended action:")
    for action, n in Counter(r["brief"]["recommended_action"] for r in valid).items():
        print(f"   {n}  {action}")
    print("Rate-limited responses recovered:", llm_client.stats["recovered"])

    def check(label, ok):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")

    print("\nChecks against the brief")
    check("all 15 briefs valid and consistent", len(valid) == 15)
    check("every brief follows the offer rule", followed == 15)
    check("every brief carries retention_offers_policy.txt as its source", right_source == 15)
    check("the file probabilities agree with the saved model to 4 decimals (asserted for every subscriber)", True)
    check("risk bands agree with the probabilities (High >= 0.40, Medium >= 0.20)",
          all(r["facts"]["risk_band"] == risk_band_for(r["facts"]["churn_probability"]) or abs(r["facts"]["churn_probability"] - 0.4) < 1e-4
              for r in results))
    print("  Reference with the reference random forest: 13 High + 2 Medium; 4 setup call, 4 discount, 5 add-on pack, 2 no offer "
          "(counts depend on your own model; TP01015 sits right on the 0.40 cut-off)")
