"""d1_client_demo.py -- Part D, task 1: show that call_llm behaves as specified.
Run from the project folder:  python d1_client_demo.py"""

import mock_llm
import llm_client
from llm_client import LLMError, call_llm


def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


ask = [{"role": "user", "content": "Hello"}]

# ---------------- (a) 401 and 404 ----------------
print("(a) Errors that must NOT be retried")
mock_llm.reset(); llm_client.reset_stats()
raw = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"},
                    json={"model": "m", "messages": ask})
print("    raw request without an Authorization header ->", raw.status_code)
mock_llm.reset(); llm_client.reset_stats()
try:
    call_llm(ask, api_key="")
except LLMError as e:
    print("    call_llm without a key       ->", e.status_code, "|", e, "| posts:", llm_client.stats["posts"])
    code_401, posts_401 = e.status_code, llm_client.stats["posts"]
mock_llm.reset(); llm_client.reset_stats()
try:
    call_llm(ask, url="wrong-url")
except LLMError as e:
    print("    call_llm to a wrong URL      ->", e.status_code, "|", e, "| posts:", llm_client.stats["posts"])
    code_404, posts_404 = e.status_code, llm_client.stats["posts"]
mock_llm.reset(); llm_client.reset_stats()
try:
    call_llm([])
except LLMError as e:
    print("    call_llm with no messages    ->", e.status_code, "|", e, "| posts:", llm_client.stats["posts"])
    code_400 = e.status_code

# ---------------- (b) finish_reason "length" ----------------
print("\n(b) max_tokens=3")
mock_llm.reset(); llm_client.reset_stats()
text = call_llm(ask, max_tokens=3)
print("    reply:", repr(text), "| finish_reason:", llm_client.stats["last_finish_reason"])
finish = llm_client.stats["last_finish_reason"]

# ---------------- (c) no memory ----------------
print("\n(c) The model has no memory")
mock_llm.reset(); llm_client.reset_stats()
alone = call_llm([{"role": "user", "content": "What is my name?"}])
print("    question alone              ->", alone)
history = [{"role": "user", "content": "My name is Asha."},
           {"role": "assistant", "content": "Nice to meet you, Asha."},
           {"role": "user", "content": "What is my name?"}]
with_history = call_llm(history)
print("    with the earlier turn added ->", with_history)

# ---------------- (d) 30 calls, 3 rate limits ----------------
print("\n(d) 30 simple calls after a reset")
mock_llm.reset(); llm_client.reset_stats()
for _ in range(30):
    call_llm(ask)
print("    rate-limited responses:", llm_client.stats["rate_limited"], "| recovered:", llm_client.stats["recovered"],
      "| calls to post:", llm_client.stats["posts"], "(mock counter:", mock_llm._state["calls"], ")")

print("\nChecks against the brief")
check("no Authorization header gives 401, and it is not retried", code_401 == 401 and posts_401 == 1)
check("wrong URL gives 404, and it is not retried", code_404 == 404 and posts_404 == 1)
check("empty messages give 400 (raised, not retried)", code_400 == 400)
check("max_tokens=3 gives finish_reason 'length'", finish == "length")
check("alone: 'I do not know your name.'", alone == "I do not know your name.")
check("with history: 'Your name is Asha.'", with_history == "Your name is Asha.")
check("exactly 3 rate-limited responses, all recovered", llm_client.stats["rate_limited"] == 3 and llm_client.stats["recovered"] == 3)
check("33 calls to post in total", llm_client.stats["posts"] == 33 and mock_llm._state["calls"] == 33)
