"""d4_rag_eval.py -- Part D, task 4: chunk, embed, evaluate retrieval, calibrate, ground, and test chunk size.
Run from the project folder:  python d4_rag_eval.py
The first run downloads the small embedding model once (about 80 MB); later runs reuse it."""

import os
import re

import numpy as np
import pandas as pd

import llm_client
import mock_llm
import rag

OUT_PATH = os.path.join("outputs", "rag_eval.csv")


def check(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def norm(text):
    """Lower-case and collapse every run of white space (the mock may return fragments with stray line breaks)."""
    return " ".join(str(text).split()).lower()


# ---------------- (a) chunking ----------------
policies = rag.load_policies()
print(f"Embedding model used: {'SentenceTransformer all-MiniLM-L6-v2' if rag.EMBEDDER == 'st' else 'Chroma ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2)'}")
print("\n(a) Chunks per file with size=400, overlap=60")
counts = {name: len(rag.chunk_text(text, 400, 60)) for name, text in policies.items()}
for name, n in counts.items():
    print(f"   {name:<34} {n}")
print("   total:", sum(counts.values()))

# ---------------- (b) embed and store ----------------
collection = rag.build_collection(400, 60)
print(f"\n(b) Collection '{collection.name}': {collection.count()} chunks, cosine distance (similarity = 1 - distance)")

# ---------------- (c) evaluate retrieval ----------------
ev = pd.read_csv(os.path.join("data", "raw", "policy_eval.csv"))
answerable = ev[ev["expected_file"].notna()]
unanswerable = ev[ev["expected_file"].isna()]
hits = {q: rag.retrieve(q, 3, collection) for q in ev["question"]}

top3_ok = sum(any(h["source"] == r.expected_file for h in hits[r.question]) for r in answerable.itertuples())
top1_ok = sum(hits[r.question][0]["source"] == r.expected_file for r in answerable.itertuples())
sim_ans = [hits[q][0]["similarity"] for q in answerable["question"]]
sim_un = [hits[q][0]["similarity"] for q in unanswerable["question"]]

STOP = mock_llm.STOP
file_words = {name: set(re.findall(r"[a-z]+", text.lower())) - STOP for name, text in policies.items()}


def keyword_pick(question):
    """File sharing the most words with the question (words in lower case, minus STOP); ties go to the alphabetically first file."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - STOP
    scores = {name: len(q_words & words) for name, words in file_words.items()}
    return max(sorted(scores), key=lambda n: scores[n])          # sorted(): ties -> alphabetically first


keyword_ok = sum(keyword_pick(r.question) == r.expected_file for r in answerable.itertuples())

print("\n(c) Retrieval on the 16 questions of policy_eval.csv (top-1 file / similarity)")
for i, r in enumerate(ev.itertuples()):
    h = hits[r.question][0]
    mark = "" if pd.isna(r.expected_file) else ("ok" if h["source"] == r.expected_file else "WRONG")
    print(f"   {i:>2}  {h['source']:<32} {h['similarity']:>7.3f}  {mark}")
print(f"   answerable: correct file in the top 3: {top3_ok} of 12, top-1 file correct: {top1_ok} of 12")
print(f"   answerable top-1 similarity: {min(sim_ans):.3f} to {max(sim_ans):.3f} (mean {np.mean(sim_ans):.3f})")
print("   unanswerable top-1 similarities:", ", ".join(f"{s:.3f}" for s in sim_un))
print(f"   keyword baseline top-1 correct: {keyword_ok} of 12")
closest = unanswerable["question"].iloc[int(np.argmax(sim_un))]
print(f"   unanswerable question closest to an answerable one: '{closest}' ({max(sim_un):.3f})")

# ---------------- (d) calibrate and ground ----------------
lowest_answerable, highest_unanswerable = min(sim_ans), max(sim_un)
threshold = round((lowest_answerable + highest_unanswerable) / 2, 2)
window = lowest_answerable - highest_unanswerable
print(f"\n(d) Threshold: midpoint of {lowest_answerable:.3f} and {highest_unanswerable:.3f} = {threshold:.2f}; "
      f"the window between the two ranges is only {window:.3f} wide")
if abs(threshold - rag.THRESHOLD) > 0.005:
    print(f"    NOTE: rag.THRESHOLD is {rag.THRESHOLD}; your midpoint is {threshold}. Report your own value and, if you like, update rag.THRESHOLD.")

mock_llm.reset()
llm_client.reset_stats()
rows = []
for r in ev.itertuples():
    grounded = rag.answer(r.question, threshold=threshold, collection=collection)["answer"]
    ungrounded = rag.answer_ungrounded(r.question)
    h = hits[r.question][0]
    answerable_q = not pd.isna(r.expected_file)
    rows.append({"question": r.question, "expected_file": r.expected_file if answerable_q else "",
                 "top1_source": h["source"], "top1_similarity": round(h["similarity"], 3),
                 "hit_at_3": any(x["source"] == r.expected_file for x in hits[r.question]) if answerable_q else "",
                 "grounded_answer": grounded, "ungrounded_answer": ungrounded, "fact": r.expected_fact})
frame = pd.DataFrame(rows)
os.makedirs("outputs", exist_ok=True)
frame.drop(columns="fact").to_csv(OUT_PATH, index=False)

ans_rows = frame[frame["expected_file"] != ""]
un_rows = frame[frame["expected_file"] == ""]
fact_in_answer = sum(norm(r.fact) in norm(r.grounded_answer) for r in ans_rows.itertuples())
fallback_ok = sum(a == rag.FALLBACK for a in un_rows["grounded_answer"])
distinct_ungrounded = frame["ungrounded_answer"].nunique()
print(f"    grounded answers containing the expected fact: {fact_in_answer} of 12")
print(f"    unanswerable questions that got the fallback sentence: {fallback_ok} of 4")
print(f"    ungrounded prompt: {distinct_ungrounded} distinct answer(s) for 16 questions: {frame['ungrounded_answer'].iloc[0]!r}")
print(f"    wrote {OUT_PATH}: {len(frame)} rows")

# ---------------- (e) chunk size matters ----------------
def chunk_study(size, overlap):
    """For the 12 answerable questions: number of chunks, facts present in the top-3 chunks, grounded answers containing the fact."""
    col = rag.build_collection(size, overlap)
    in_top3 = in_answer = 0
    for r in answerable.itertuples():
        top3 = rag.retrieve(r.question, 3, col)
        in_top3 += any(norm(r.expected_fact) in norm(h["text"]) for h in top3)
        in_answer += norm(r.expected_fact) in norm(rag.answer(r.question, threshold=threshold, collection=col)["answer"])
    return col.count(), in_top3, in_answer


print("\n(e) Chunk size study (12 answerable questions)")
print("    size/overlap   chunks   fact in top-3 chunks   grounded answers with the fact")
study = {}
for size, overlap in [(400, 60), (200, 30)]:
    study[(size, overlap)] = chunk_study(size, overlap)
    n, t3, an = study[(size, overlap)]
    print(f"    {size}/{overlap:<10}  {n:>5}   {t3:>10} of 12          {an:>10} of 12")

# ---------------- checks against the brief ----------------
print("\nChecks against the brief")
check("chunk counts: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2 (13)",
      list(counts.values()) == [2, 3, 3, 3, 2] and sum(counts.values()) == 13)
check(f"top-3 file hits 12 of 12 (got {top3_ok}) and top-1 file 12 of 12 (got {top1_ok})", top3_ok == 12 and top1_ok == 12)
check(f"answerable top-1 similarity range {min(sim_ans):.3f} to {max(sim_ans):.3f} (reference 0.334 to 0.637, +/-0.05)",
      abs(min(sim_ans) - 0.334) <= 0.05 and abs(max(sim_ans) - 0.637) <= 0.05)
ref_un = [-0.047, 0.069, 0.295, 0.304]
check("unanswerable similarities " + ", ".join(f"{s:.3f}" for s in sorted(sim_un)) + " (reference -0.047, 0.069, 0.295, 0.304, +/-0.05)",
      all(abs(a - b) <= 0.05 for a, b in zip(sorted(sim_un), ref_un)))
check(f"keyword baseline {keyword_ok} of 12 (reference 9, +/-1)", abs(keyword_ok - 9) <= 1)
check(f"threshold {threshold:.2f} (reference about 0.32)", abs(threshold - 0.32) <= 0.05)
check("12 of 12 grounded answers contain the expected fact", fact_in_answer == 12)
check("4 of 4 unanswerable questions get the fallback sentence", fallback_ok == 4)
check("ungrounded prompt gives the same invented answer for every question", distinct_ungrounded == 1)
check("chunk size 200/30: 25 chunks", study[(200, 30)][0] == 25)
check(f"chunk size 200/30: fact in top-3 for {study[(200, 30)][1]} of 12 (reference 11; 400/60: {study[(400, 60)][1]}, reference 12)",
      study[(200, 30)][1] == 11 and study[(400, 60)][1] == 12)
check(f"chunk size 200/30: {study[(200, 30)][2]} of 12 grounded answers contain the fact (reference 8; 400/60: {study[(400, 60)][2]}, reference 12)",
      study[(200, 30)][2] == 8 and study[(400, 60)][2] == 12)
