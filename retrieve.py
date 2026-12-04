"""
retrieve.py - STEP 5 + STEP 8: semantic search, with permissions enforced INSIDE the search.

Concept: SEMANTIC SEARCH
  1. Embed the question (same model as the chunks).
  2. Compare the question vector with chunk vectors (cosine similarity).
  3. Return the TOP_K highest-scoring chunks.
  Because all vectors have length 1, cosine similarity = dot product.

Concept: PRE-FILTERING (the heart of this project)
  BEFORE scoring, we throw away every chunk the user may not read. The search
  then only ever "sees" allowed chunks.

  Why not search everything and remove forbidden chunks afterwards
  ("post-filtering")?
    - LEAK RISK: one forgotten check and secret text reaches the LLM / logs.
    - TOP-K STARVATION: if the 4 best matches are all forbidden, removing them
      leaves the user with 0 results, even though allowed answers existed
      further down the list.
  Pre-filtering avoids both. Vector databases support this with metadata
  filters (e.g. MongoDB Atlas `filter`, Chroma `where`).

  The filter is built from the LOGGED-IN USER (server side), never from
  anything in the question - so "show me HR documents" typed by a billing user
  changes nothing.

Run:  python retrieve.py rahul "What are the consultant salary bands?"
"""
import json
import sys

import numpy as np

from access import can_access, get_user
from config import CHUNKS_FILE, TOP_K, VECTORS_FILE
from index import embed


class Retriever:
    def __init__(self):
        # load the "vector store" once into memory
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        self.vectors = np.load(VECTORS_FILE)
        assert len(self.chunks) == len(self.vectors), "chunks.json and vectors.npy are out of sync - re-run index.py"

    def allowed_indexes(self, user: dict) -> np.ndarray:
        """Positions of the chunks this user may see (and that are not quarantined)."""
        return np.array(
            [i for i, c in enumerate(self.chunks) if can_access(user, c) and not c.get("quarantined")],
            dtype=int,
        )

    def search_vector(self, query_vector: np.ndarray, user: dict, top_k: int = TOP_K) -> list[dict]:
        allowed = self.allowed_indexes(user)               # 1. PRE-FILTER
        if len(allowed) == 0:
            return []
        scores = self.vectors[allowed] @ query_vector      # 2. score ONLY allowed chunks
        best = allowed[np.argsort(scores)[::-1][:top_k]]   # 3. keep the best top_k
        return [{**self.chunks[i], "score": float(self.vectors[i] @ query_vector)} for i in best]

    def search(self, question: str, user_id: str, top_k: int = TOP_K) -> list[dict]:
        user = get_user(user_id)                           # current permissions, read fresh
        query_vector = embed([question], "RETRIEVAL_QUERY")[0]
        return self.search_vector(query_vector, user, top_k)

    def accessible_documents(self, user_id: str) -> list[str]:
        user = get_user(user_id)
        return sorted({self.chunks[i]["source"] for i in self.allowed_indexes(user)})


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('Usage: python retrieve.py <user_id> "<question>"')
    user_id, question = sys.argv[1], " ".join(sys.argv[2:])
    print(f"User: {user_id}   Question: {question}\n")
    hits = Retriever().search(question, user_id)
    if not hits:
        print("No accessible chunks.")
    for rank, hit in enumerate(hits, start=1):
        print(f"#{rank}  score {hit['score']:.3f}  {hit['source']} (page {hit['page']})")
        print("    " + hit["text"][:160].replace("\n", " ") + "...\n")
