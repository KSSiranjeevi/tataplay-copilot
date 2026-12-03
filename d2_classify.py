"""d2_classify.py -- Part D, task 2: prompt design and few-shot classification of support tickets.
Run from the project folder:  python d2_classify.py
Chain:  ChatPromptTemplate | classify (plain function calling call_llm) | StrOutputParser"""

import os
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client
import mock_llm
from llm_client import call_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}      # LangChain message type -> chat API role

# ---------------- data ----------------
tickets = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)      # drop the four unreadable "..." tickets
examples = pd.read_csv(os.path.join("data", "raw", "few_shot_examples.csv"))
print(f"Readable tickets: {len(tickets)}   few-shot examples: {len(examples)}")

# ---------------- the three system prompts ----------------
WEAK = "TICKET CLASSIFIER. Classify the ticket."

STRONG = (
    "TICKET CLASSIFIER. You are a customer-support agent for a satellite TV provider. "
    "Your task is to classify each support ticket into exactly one category. "
    "The allowed labels are: billing, signal, plan_change, cancellation. "
    "Respond with only the label, in lower case, and nothing else. "
    "Do not create new labels."
)

# The mock reads examples written exactly as  "Ticket: <text>" newline "Label: <label>".
shots = "\n\n".join(f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples())
FEW_SHOT = STRONG + "\n\nExamples:\n" + shots


def escape_braces(text):
    """Double every curly brace so that ChatPromptTemplate treats the system text literally."""
    return text.replace("{", "{{").replace("}", "}}")


def classify(prompt_value):
    """Plain function in the chain: turn the prompt value into chat messages, call the model, return the text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)


def build_chain(system_text):
    """prompt | classify | StrOutputParser, with the given system prompt and the ticket text as the human message."""
    prompt = ChatPromptTemplate.from_messages([("system", escape_braces(system_text)), ("human", "{ticket}")])
    return prompt | classify | StrOutputParser()


def run(system_text):
    """Classify all readable tickets with one prompt (after mock_llm.reset()); return (outputs, recovered rate limits)."""
    mock_llm.reset()
    llm_client.reset_stats()
    chain = build_chain(system_text)
    outputs = [chain.invoke({"ticket": text}) for text in tickets["text"]]
    return outputs, llm_client.stats["recovered"]


results, recovered, summary = {}, {}, []
for name, system_text in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW_SHOT)]:
    outputs, rec = run(system_text)
    results[name], recovered[name] = outputs, rec
    valid = sum(o.strip() in LABELS for o in outputs)
    correct = sum(o.strip() == t for o, t in zip(outputs, tickets["true_category"]))
    summary.append({"prompt": name, "valid_labels": f"{valid} of {len(tickets)}",
                    "correct": correct, "accuracy": f"{correct / len(tickets) * 100:.2f}%", "recovered_429": rec})
print()
print(pd.DataFrame(summary).to_string(index=False))

# ---------------- write outputs/ticket_classification.csv ----------------
os.makedirs("outputs", exist_ok=True)
out = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                    "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out.to_csv(os.path.join("outputs", "ticket_classification.csv"), index=False)
print(f"\nWrote outputs/ticket_classification.csv: {len(out)} rows")

# ---------------- the tickets few-shot still gets wrong ----------------
wrong = tickets.assign(few_shot=results["few_shot"])
wrong = wrong[wrong["few_shot"] != wrong["true_category"]]
print(f"\nTickets that few-shot still gets wrong: {len(wrong)}")
for r in wrong.itertuples():
    print(f"  {r.ticket_id}: true {r.true_category}, few-shot said {r.few_shot}\n      {r.text}")

# ---------------- checks (exact references) ----------------
def valid_count(name):
    return sum(o.strip() in LABELS for o in results[name])


def correct_count(name):
    return sum(o.strip() == t for o, t in zip(results[name], tickets["true_category"]))


def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


print("\nChecks against the brief (exact)")
check("146 readable tickets", len(tickets) == 146)
check("weak prompt: 0 of 146 valid labels", valid_count("weak") == 0)
check("zero-shot: 146 valid, 123 correct (84.25%)", valid_count("zero_shot") == 146 and correct_count("zero_shot") == 123)
check("few-shot: 146 valid, 142 correct (97.26%)", valid_count("few_shot") == 146 and correct_count("few_shot") == 142)
check("18 recovered rate limits in every run", all(v == 18 for v in recovered.values()))
check("ticket_classification.csv has the stated columns",
      list(pd.read_csv(os.path.join("outputs", "ticket_classification.csv")).columns)
      == ["ticket_id", "true_category", "zero_shot", "few_shot"])
