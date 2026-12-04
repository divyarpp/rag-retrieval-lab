"""
retrieve.py - STEP 5: find the chunks whose meaning is closest to a question.

Concept: SEMANTIC SEARCH
  1. Embed the question (same model as the chunks).
  2. Compare the question vector with every chunk vector (cosine similarity).
  3. Return the TOP_K highest-scoring chunks.

Because all vectors have length 1, cosine similarity = dot product, and
"vectors @ query" computes the score for ALL chunks in one line.

Run:  python retrieve.py "When is payment due?"
"""
import json
import sys

import numpy as np

from config import CHUNKS_FILE, TOP_K, VECTORS_FILE
from index import embed


class Retriever:
    def __init__(self):
        # load the "vector store" once into memory
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        self.vectors = np.load(VECTORS_FILE)

    def search(self, question: str, top_k: int = TOP_K) -> list[dict]:
        query_vector = embed([question], "RETRIEVAL_QUERY")[0]
        scores = self.vectors @ query_vector               # one similarity score per chunk
        best = np.argsort(scores)[::-1][:top_k]            # indexes of the highest scores
        return [{**self.chunks[i], "score": float(scores[i])} for i in best]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "When is payment due?"
    print(f"Question: {question}\n")
    for rank, hit in enumerate(Retriever().search(question), start=1):
        print(f"#{rank}  score {hit['score']:.3f}  {hit['source']} (page {hit['page']})")
        print("    " + hit["text"][:160].replace("\n", " ") + "...\n")
