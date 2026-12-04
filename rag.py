"""rag.py -- retrieval-augmented policy assistant (Part D, task 4): chunk, embed, retrieve, answer.
Also reused by the Retention Copilot (task 5) to fetch policy text."""

import glob
import os
import re

import chromadb
from chromadb.utils import embedding_functions

import llm_client
from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32            # rejection threshold chosen in d4_rag_eval.py (midpoint between the two similarity ranges)
TOP_K = 3

# Which embedding model: "onnx" = Chroma's ONNXMiniLM_L6_V2 (the same all-MiniLM-L6-v2 model, no PyTorch needed);
# "st" = SentenceTransformerEmbeddingFunction (needs PyTorch). Set the environment variable RAG_EMBEDDER=st to use it.
EMBEDDER = os.environ.get("RAG_EMBEDDER", "onnx").lower()


def chunk_text(text, size=400, overlap=60):
    """Cut `text` into chunks of `size` characters; each chunk starts `size - overlap` characters after the previous one.
    A start position is used only while start + overlap < len(text), so no chunk holds only text already covered."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def make_embedding_function():
    """Return the embedding function chosen by EMBEDDER (the README states which one was used)."""
    if EMBEDDER == "st":
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return embedding_functions.ONNXMiniLM_L6_V2()


def load_policies(policy_dir=POLICY_DIR):
    """Return {file name: text} for every .txt file in the policy folder, in alphabetical order."""
    files = sorted(glob.glob(os.path.join(policy_dir, "*.txt")))
    return {os.path.basename(f): open(f, encoding="utf-8").read() for f in files}


_collections = {}            # cache: (size, overlap) -> collection


def build_collection(size=400, overlap=60, embedding_function=None):
    """Chunk every policy file, embed the chunks and store them in an in-memory Chroma collection (cosine distance)."""
    key = (size, overlap)
    if key in _collections and embedding_function is None:
        return _collections[key]
    client = chromadb.Client()
    name = f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(
        name=name,
        embedding_function=embedding_function or make_embedding_function(),
        configuration={"hnsw": {"space": "cosine"}},          # cosine distance; similarity = 1 - distance
    )
    ids, documents, metadatas = [], [], []
    for source, text in load_policies().items():
        for n, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}::{n}")                       # unique id per chunk
            documents.append(chunk)
            metadatas.append({"source": source, "chunk": n})
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    if embedding_function is None:
        _collections[key] = collection
    return collection


def retrieve(query, k=TOP_K, collection=None):
    """Return the k most similar chunks as a list of {'source', 'similarity', 'text'} (best first)."""
    collection = collection or build_collection()
    result = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    return [{"source": meta["source"], "similarity": 1 - dist, "text": doc}
            for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])]


GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only the context below. "
                   "If the context does not contain the answer, say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def build_user_message(hits, question):
    """CONTEXT: newline, each chunk preceded by [file name] on its own line and separated by blank lines, newline QUESTION: newline, question."""
    blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return f"CONTEXT:\n{blocks}\nQUESTION:\n{question}"


def answer(question, threshold=THRESHOLD, collection=None):
    """Grounded answer. Below the threshold: return the fallback sentence WITHOUT calling the model.
    Returns {'answer': text, 'sources': [file names]}."""
    hits = retrieve(question, TOP_K, collection)
    if hits[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": []}
    messages = [{"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": build_user_message(hits, question)}]
    return {"answer": call_llm(messages), "sources": [h["source"] for h in hits]}


def answer_ungrounded(question):
    """The same question without any context and without a threshold (to show what an ungrounded model does)."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])
