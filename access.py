"""
access.py - who is allowed to see what.

Concept: MULTI-TENANT
  One system serves several organisations ("tenants"): City Hospital and
  Green Valley Clinic. A tenant must NEVER see another tenant's data.

Concept: ACL (Access Control List)
  Each document has a list of who may read it. Here: its tenant + department.
  acl/documents.json  -> document  -> {tenant, department}
  acl/users.json      -> user      -> {tenant, departments}

Concept: FAIL CLOSED
  If anything is missing or unknown (no tenant, unknown user, document not in
  the ACL), the answer is "NO ACCESS". Security bugs then hide data instead of
  leaking it.
"""
import json

from config import ACL_DIR

PUBLIC = "public"


def _load(name: str) -> dict:
    data = json.loads((ACL_DIR / name).read_text(encoding="utf-8"))
    data.pop("_comment", None)
    return data


def load_document_acl() -> dict:
    return _load("documents.json")


def load_users() -> dict:
    return _load("users.json")


def get_user(user_id: str) -> dict:
    """Read the user's CURRENT permissions (re-read every request: revocation is instant)."""
    users = load_users()
    if user_id not in users:
        raise PermissionError(f"Unknown user: {user_id!r}")
    return {"id": user_id, **users[user_id]}


def can_access(user: dict, chunk: dict) -> bool:
    """The single rule that decides access. Everything else relies on this."""
    tenant = chunk.get("tenant")
    department = chunk.get("department")
    if not tenant or not department or not user.get("tenant"):
        return False                                   # fail closed
    if tenant != user["tenant"]:
        return False                                   # tenant isolation
    return department == PUBLIC or department in user.get("departments", [])
