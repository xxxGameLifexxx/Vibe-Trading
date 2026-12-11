"""Content identity used by persistent memory's optional duplicate guard."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.product.resources.frontmatter import parse_frontmatter


def content_hash(name: str, description: str, content: str = "") -> str:
    """Generate deterministic hash for deduplication."""
    payload = f"{name.strip().lower()}|{description.strip().lower()}|{content.strip().lower()}"
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _same_saved_payload(path: Path, proposed: str) -> bool:
    """Compare persisted content, ignoring lifecycle bookkeeping metadata."""
    try:
        current = path.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeError):
        # A failed write may leave incomplete UTF-8. It cannot establish a
        # duplicate and must not prevent a later save from repairing the file.
        return False
    current_meta, current_body = parse_frontmatter(current)
    proposed_meta, proposed_body = parse_frontmatter(proposed)
    return current_meta.get("type") == proposed_meta.get("type") and content_hash(
        str(current_meta.get("name", "")),
        str(current_meta.get("description", "")),
        current_body,
    ) == content_hash(
        str(proposed_meta.get("name", "")),
        str(proposed_meta.get("description", "")),
        proposed_body,
    )
