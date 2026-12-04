# Permission-Aware Multi-Tenant RAG (work in progress)

Ask questions about an organisation's documents and get answers **with source and page citations**, where each user can only ever retrieve documents they are allowed to see.

> Status: Part A (RAG core) done. Part B (tenants, roles, permission filtering, leak tests, web app) in progress.

All documents in `sample_docs/` are **fictional** (two made-up organisations: *City Hospital* and *Green Valley Clinic*) and exist only to demo the system. They are not medical advice.

## Pipeline

```
sample_docs/*.md ──make_pdfs.py──▶ data/*.pdf
data/*.pdf ──ingest.py──▶ pages (text + source + page)
pages ──chunk.py──▶ ~500-char overlapping chunks
chunks ──index.py──▶ Gemini embeddings (768-d, normalised) in store/vectors.npy
question ──retrieve.py──▶ top-k chunks by cosine similarity
question + chunks ──rag.py──▶ Gemini answer with [n] citations, or "I don't know"
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (cmd)
pip install -r requirements.txt
# create .env containing: GEMINI_API_KEY=your-key

python make_pdfs.py
python ingest.py
python chunk.py
python index.py
python rag.py "What is the door-to-needle target for stroke?"
python rag.py                   # interactive mode
```
