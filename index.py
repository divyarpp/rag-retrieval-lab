"""
index.py - STEP 4: turn every chunk into an embedding (a vector) and save it.

Input : store/chunks.json
Output: store/vectors.npy  (one row of numbers per chunk, same order as chunks.json)

Concept: EMBEDDING = a list of numbers that represents the MEANING of a text.
         Texts with similar meaning get vectors that point in similar directions.
Concept: INDEXING  = doing this ONCE for all documents, ahead of time, so that
         answering a question later is fast.
Concept: VECTOR STORE = where vectors are kept. Ours is a simple NumPy file -
         perfect for a few thousand chunks. Vector databases (Chroma, MongoDB
         Atlas, Pinecone...) do the same job at millions-of-chunks scale.

Run:  python index.py
"""
import json

import numpy as np
from google import genai
from google.genai import types

from config import CHUNKS_FILE, EMBED_DIM, EMBED_MODEL, VECTORS_FILE

client = genai.Client()


def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Embed a list of texts and return a (len(texts), EMBED_DIM) array of unit-length vectors.

    task_type tells Gemini how the text will be used:
      "RETRIEVAL_DOCUMENT" for chunks we store,
      "RETRIEVAL_QUERY"    for the user's question.
    The model optimises the vectors so questions land close to their answers.
    """
    vectors = []
    for start in range(0, len(texts), 50):          # send 50 texts per API call
        batch = texts[start:start + 50]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        vectors.extend(e.values for e in result.embeddings)
    vectors = np.array(vectors, dtype=np.float32)
    # Normalise every vector to length 1. Then "cosine similarity" is just a dot product.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    # We embed the file name together with the text, so a chunk that says
    # "payment is due in 30 days" still "knows" it is about City Hospital billing.
    texts = [f"{c['source']}\n{c['text']}" for c in chunks]
    vectors = embed(texts, "RETRIEVAL_DOCUMENT")
    np.save(VECTORS_FILE, vectors)
    print(f"Embedded {len(chunks)} chunks -> vectors of shape {vectors.shape}")
    print(f"Saved to {VECTORS_FILE.name}")


if __name__ == "__main__":
    main()
