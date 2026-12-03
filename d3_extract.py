"""d3_extract.py -- Part D, task 3: validated structured extraction with retry and graceful failure.
Run from the project folder:  python d3_extract.py
Chain: ChatPromptTemplate | extract (plain function calling call_llm) | PydanticOutputParser(TicketRecord)"""

import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm
from llm_client import call_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}
MAX_RETRIES = 2                      # after the first attempt, at most 2 more tries


class TicketRecord(BaseModel):
    """The fields we want out of every support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---------------- 1. What Pydantic does: three hand-made inputs ----------------
print("1. Pydantic on three hand-made inputs")
converted = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print(f"   urgency given as the string '3' -> stored as {converted.urgency!r} (type {type(converted.urgency).__name__})")
demo_errors = {}
for label, kwargs in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                      ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        TicketRecord(**kwargs)
    except ValidationError as e:
        err = e.errors()[0]
        demo_errors[label] = (err["loc"][0], err["type"])
        print(f"   {label:<18} -> ValidationError: field '{err['loc'][0]}', error type '{err['type']}'")

# ---------------- 2. The chain ----------------
parser = PydanticOutputParser(pydantic_object=TicketRecord)
SYSTEM = ("TICKET EXTRACTOR. Extract the fields of the customer support ticket. "
          "Reply with one JSON object only and nothing else.\n{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]) \
    .partial(format_instructions=parser.get_format_instructions())

last_reply = {"text": None}          # the raw text of the latest model reply (needed for the retry message)


def extract(prompt_value):
    """Plain function in the chain: send the prompt's messages to the model and return its text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    last_reply["text"] = call_llm(messages)
    return last_reply["text"]


chain = prompt | extract | parser


def failure_kind(ticket_text, error):
    """Name the kind of first-attempt failure: unreadable ticket, chatty prose, wrong urgency or wrong category."""
    if ticket_text.strip() in ("", "..."):
        return "not JSON: unreadable ticket"
    cause = error.__cause__                      # for schema errors the parser keeps the original ValidationError here
    if isinstance(cause, ValidationError):
        field = cause.errors()[0]["loc"][0]
        return "schema: urgency out of range" if field == "urgency" else "schema: category not allowed"
    return "not JSON: chatty prose"


def extract_with_retry(ticket_text):
    """Return (record or None, attempts, first-attempt failure kind or None).
    On a parse failure, append the bad reply and a message starting with 'VALIDATION ERROR' and ask again (max 2 retries).
    A ticket that still fails is NOT raised as an error: it is returned as None so the run can carry on."""
    first_failure = None
    try:
        return chain.invoke({"ticket": ticket_text}), 1, None
    except OutputParserException as e:
        first_failure = failure_kind(ticket_text, e)
        error = e
    messages = [{"role": ROLE[m.type], "content": m.content}
                for m in prompt.invoke({"ticket": ticket_text}).to_messages()]
    for attempt in range(2, MAX_RETRIES + 2):
        messages += [{"role": "assistant", "content": last_reply["text"]},
                     {"role": "user", "content": f"VALIDATION ERROR: {error}"}]
        last_reply["text"] = call_llm(messages)
        try:
            return parser.parse(last_reply["text"]), attempt, first_failure
        except OutputParserException as e:
            error = e
    return None, MAX_RETRIES + 1, first_failure


# ---------------- 3. Run all 150 tickets in file order ----------------
tickets = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
mock_llm.reset()
llm_client.reset_stats()
rows, first_failures = [], Counter()
for t in tickets.itertuples():
    record, attempts, failure = extract_with_retry(t.text)
    if failure:
        first_failures[failure] += 1
    rows.append({"ticket_id": t.ticket_id, "status": "valid" if record else "manual_review",
                 "attempts": attempts, "record": json.loads(record.model_dump_json()) if record else None})

os.makedirs("outputs", exist_ok=True)
with open(os.path.join("outputs", "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

valid_first = sum(r["status"] == "valid" and r["attempts"] == 1 for r in rows)
valid_retry = sum(r["status"] == "valid" and r["attempts"] == 2 for r in rows)
manual = sum(r["status"] == "manual_review" for r in rows)
records = [r["record"] for r in rows if r["record"]]
refund = sum(r["wants_refund"] for r in records)
no_id = sum(r["subscriber_id"] is None for r in records)

print("\n3. Run over all", len(tickets), "tickets (file order, after mock_llm.reset())")
print(f"   valid on the first attempt : {valid_first}")
print(f"   valid after one retry      : {valid_retry}")
print(f"   manual_review              : {manual}")
print(f"   first-attempt failures     : {sum(first_failures.values())}")
for kind, n in sorted(first_failures.items()):
    print(f"      {kind}: {n}")
print(f"   rate-limited responses recovered: {llm_client.stats['recovered']}")
print(f"   among the {len(records)} valid records: wants_refund true = {refund}, subscriber_id null = {no_id}")
print("   wrote outputs/ticket_extractions.jsonl:", len(rows), "lines")

# ---------------- checks (exact references) ----------------
def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


print("\nChecks against the brief (exact)")
check("urgency '3' converted to the integer 3", converted.urgency == 3 and isinstance(converted.urgency, int))
check("urgency=9 and category='refund' raise ValidationError on the right fields",
      demo_errors == {"urgency=9": ("urgency", "less_than_equal"), "category='refund'": ("category", "literal_error")})
check("118 valid on the first attempt, 28 after one retry, 4 manual_review", (valid_first, valid_retry, manual) == (118, 28, 4))
check("32 first-attempt failures: 16 not JSON (12 chatty + 4 unreadable) and 16 schema (6 urgency, 10 category)",
      dict(first_failures) == {"not JSON: chatty prose": 12, "not JSON: unreadable ticket": 4,
                               "schema: urgency out of range": 6, "schema: category not allowed": 10})
check("23 rate-limited responses recovered", llm_client.stats["recovered"] == 23)
check("31 wants_refund true and 75 null subscriber_id among the 146 valid records", (refund, no_id) == (31, 75))
check("the run never crashed and wrote 150 lines", len(rows) == 150)
