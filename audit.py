"""
audit.py - record who asked what, and exactly which chunks they were shown.

Concept: AUDIT LOG
  Regulated organisations (hospitals, banks) must be able to answer
  "who saw this confidential document, and when?". We append one JSON line per
  question to logs/audit.jsonl. Append-only = easy to read, hard to lose.
"""
import json
from datetime import datetime, timezone

from config import AUDIT_FILE


def log_event(user: dict, question: str, hits: list[dict], answer: str):
    AUDIT_FILE.parent.mkdir(exist_ok=True)
    event = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "user": user["id"],
        "tenant": user["tenant"],
        "question": question,
        "chunks_shown": [h["id"] for h in hits],
        "answer_preview": answer[:200],
    }
    with AUDIT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_events(limit: int = 50) -> list[dict]:
    if not AUDIT_FILE.exists():
        return []
    lines = AUDIT_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[-limit:]][::-1]   # newest first
