"""
config.py - all settings in ONE place.

Every other file imports from here, so if you want to change a model or the
chunk size, you only change it here.
"""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from the .env file

# ---------- Folders ----------
ROOT = Path(__file__).parent          # the project folder
SAMPLE_DOCS_DIR = ROOT / "sample_docs"  # our fictional documents (Markdown, committed to git)
DATA_DIR = ROOT / "data"              # PDFs made from sample_docs (not committed)
STORE_DIR = ROOT / "store"            # generated files: pages, chunks, vectors (not committed)

ACL_DIR = ROOT / "acl"                # who owns each document + demo users (committed)
AUDIT_FILE = ROOT / "logs" / "audit.jsonl"  # one line per question asked (not committed)

PAGES_FILE = STORE_DIR / "pages.json"
CHUNKS_FILE = STORE_DIR / "chunks.json"
VECTORS_FILE = STORE_DIR / "vectors.npy"

# ---------- Models ----------
CHAT_MODEL = "gemini-3.5-flash-lite"      # the LLM that writes answers
EMBED_MODEL = "gemini-embedding-001"      # turns text into vectors
EMBED_DIM = 768                           # vector length (smaller = less storage, still accurate)

# ---------- Chunking ----------
CHUNK_SIZE = 700      # max characters per chunk (~150 words)
CHUNK_OVERLAP = 120   # characters repeated between neighbouring chunks

# ---------- Retrieval ----------
TOP_K = 4             # how many chunks we give the LLM for each question
