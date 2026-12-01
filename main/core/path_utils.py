"""Platform-aware path helpers used by file operations.

These helpers intentionally avoid ``Path.resolve()`` for identity checks because
rename operations act on directory entries, not on fully resolved symlink
targets. For safety we normalize to absolute lexical paths and apply
case-folding only on platforms that are commonly case-insensitive by default.
``resolved_path_key`` is the exception: duplicate analysis must recognize one
file listed under several spellings, so it follows links.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def absolute_path_text(path: Path) -> str:
    """Return a normalized absolute path string without resolving symlinks."""
    return os.path.abspath(os.path.normpath(str(path)))


def normalized_path_key(path: Path) -> str:
    """Return a conservative identity key for path comparisons.

    Windows is treated as case-insensitive.
    macOS is also treated conservatively as case-insensitive because the default
    filesystem layout is commonly case-insensitive, and rejecting ambiguous
    plans is safer than allowing a risky collision.
    Linux and other POSIX platforms keep case sensitivity by default.
    """
    normalized = absolute_path_text(path)
    if sys.platform.startswith("win"):
        return os.path.normcase(normalized)
    if sys.platform == "darwin":
        return normalized.casefold()
    return normalized


def resolved_path_key(path: Path) -> str:
    """Return an identity key shared by every spelling of the same file.

    Symlinks, junctions, and mapped drives are followed, so a file reached through two
    routes yields one key. Hard links keep distinct keys because each is its own entry.
    """
    return normalized_path_key(Path(os.path.realpath(path)))


def paths_match(a: Path, b: Path) -> bool:
    """Return whether two paths should be treated as the same filesystem entry."""
    return normalized_path_key(a) == normalized_path_key(b)


def stable_path_sort_key(path: Path) -> tuple[str, str]:
    """Return a deterministic lexical sort key that respects platform casing."""
    absolute_text = absolute_path_text(path)
    return normalized_path_key(path), absolute_text