"""File placement and atomic publication for persistent memory notes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from src.product.resources.frontmatter import parse_frontmatter


def write_memory_text(path: Path, text: str) -> None:
    """Publish complete UTF-8 text with a same-directory replacement."""
    pending = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        pending.write_text(text, encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _read_saved_titles(path: Path) -> tuple[str, ...] | None:
    """Return saved title spellings, or None if the destination is free."""
    try:
        # An old interrupted write can leave the name intact even when
        # the body ends with an incomplete UTF-8 character.
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
    except FileNotFoundError:
        return None
    metadata, _ = parse_frontmatter(text, literal_fields=("name",))
    title = metadata.get("name")
    if title is None:
        return ()
    if title.startswith(('"', "'")):
        # Legacy files can delimit a scalar with quotes, and older tool
        # writes also stored literal quote characters in the same field.
        parsed, _ = parse_frontmatter(text)
        return (title, parsed["name"])
    return (title,)


def select_save_path(primary: Path, title: str) -> Path:
    """Keep existing title locations and disambiguate a shared filename."""
    digest = hashlib.sha256(title.encode()).hexdigest()[:24]
    alternate = primary.with_stem(f"{primary.stem}.{digest}")
    alternate_titles = _read_saved_titles(alternate)
    # Check the alternate even if the primary occupant has been deleted.
    if alternate_titles is not None and title in alternate_titles:
        return alternate
    primary_titles = _read_saved_titles(primary)
    if primary_titles is None or title in primary_titles:
        return primary
    if alternate_titles is not None:
        raise ValueError(f"Cannot save {title!r}: both memory filenames are in use")
    return alternate


def update_memory_index(
    index_path: Path,
    title: str,
    filename: str,
    description: str,
    *,
    max_lines: int,
    legacy_filename: str | None = None,
) -> None:
    """Append or update a note in the Markdown memory index."""
    new_line = f"- [{title}]({filename}) — {description}"

    if index_path.exists():
        lines = index_path.read_text(encoding="utf-8").split("\n")
        if legacy_filename is not None:
            stale_prefix = f"- [{title}]({legacy_filename})"
            lines = [line for line in lines if not line.startswith(stale_prefix)]
        updated = False
        # Match on the filename, not just the title: two different
        # memory_types produce two different files for the same title
        # (add() names the file "{memory_type}_{slug}.md"), and matching
        # on title alone made the second add() silently clobber the
        # first entry's index row even though both files exist on disk.
        target_prefix = f"- [{title}]({filename})"
        for i, line in enumerate(lines):
            if line.startswith(target_prefix):
                lines[i] = new_line
                updated = True
                break
        if not updated:
            lines.append(new_line)
        text = "\n".join(lines[:max_lines])
    else:
        text = new_line

    write_memory_text(index_path, text)
