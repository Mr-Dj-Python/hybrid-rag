import hashlib
from pathlib import Path


def compute_doc_version(path: Path) -> int:
    """Content-derived version, not a monotonic counter. Callers only ever
    compare it for equality (did the source change since it was cached?),
    so a stable hash truncated to a reasonable int is sufficient — no
    collision risk worth worrying about at this corpus's scale."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return int(digest[:8], 16)
