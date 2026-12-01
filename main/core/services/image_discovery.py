"""Image discovery service."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Callable, Iterator

from ..exceptions import OperationCancelledError
from ..path_utils import normalized_path_key, resolved_path_key


def _iter_directory_entries(folder: Path, recursive: bool) -> Iterator[os.DirEntry]:
    """Yield every entry below *folder*, like ``iterdir()`` or ``rglob("*")``.

    Directory entries carry their file type on Windows, so callers can classify entries
    without a stat call per file. Recursive scans skip unreadable subdirectories and do not
    descend into symlinked directories, matching ``Path.rglob``.
    """
    if not recursive:
        with os.scandir(folder) as entries:
            yield from entries
        return

    pending = [str(folder)]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    yield entry
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue


def discover_paths(
    folder: Path,
    supported_formats: set[str],
    recursive: bool = False,
    max_count: int = 2000,
    progress_callback: Callable[[int, int], None] | None = None,
    progress_interval: int = 400,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[Path]:
    """Discover file paths in *folder* matching the provided extensions."""
    if not folder.exists() or not folder.is_dir():
        return []

    if max_count <= 0:
        return []

    matched_paths: list[Path] = []
    scanned_count = 0
    callback_interval = max(1, int(progress_interval))

    for entry in _iter_directory_entries(folder, recursive):
        if cancel_callback is not None and cancel_callback():
            raise OperationCancelledError()
        scanned_count += 1

        path = Path(entry.path)
        ext = path.suffix.lower().lstrip(".")
        # The extension test is free; the file-type test may need a stat on some platforms.
        if ext in supported_formats and _entry_is_file(entry):
            matched_paths.append(path)

        if progress_callback is not None and scanned_count % callback_interval == 0:
            progress_callback(scanned_count, len(matched_paths))

    if progress_callback is not None:
        progress_callback(scanned_count, len(matched_paths))

    matched_paths.sort()
    return matched_paths[:max_count]


def _entry_is_file(entry: os.DirEntry) -> bool:
    try:
        return entry.is_file()
    except OSError:
        return False


def normalize_source_folders(source_folders: list[Path]) -> list[Path]:
    """Return the existing directories among *source_folders*, each listed once."""
    normalized: list[Path] = []
    seen: set[str] = set()
    for folder in source_folders:
        if folder is None:
            continue
        path = Path(folder)
        if not path.is_dir():
            continue
        key = normalized_path_key(path)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(path)
    return normalized


def collect_source_paths(
    source_folders: list[Path],
    supported_formats: set[str],
    *,
    recursive: bool,
    max_total_files: int,
    seen_keys: set[str],
    already_collected_count: int = 0,
    folder_callback: Callable[[int, int, Path], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> tuple[list[Path], bool]:
    """Discover matching files across several folders under one shared file limit.

    *seen_keys* carries the files collected so far, so a file reachable from overlapping
    folders (nested, or the same place through a link or mapped drive) is listed once; pass
    the same set to successive calls to share it between them.
    A *max_total_files* of zero means no limit. Returns the new paths and whether the limit
    cut the scan short.
    """
    collected_paths: list[Path] = []
    truncated_by_file_limit = False
    total_sources = max(1, len(source_folders))

    for folder_index, folder in enumerate(source_folders, start=1):
        if cancel_callback is not None and cancel_callback():
            raise OperationCancelledError()

        remaining = max_total_files - (already_collected_count + len(collected_paths))
        if max_total_files > 0 and remaining <= 0:
            truncated_by_file_limit = True
            break

        if folder_callback is not None:
            folder_callback(folder_index, total_sources, folder)

        discovered = discover_paths(
            folder,
            supported_formats,
            recursive=recursive,
            max_count=remaining if max_total_files > 0 else sys.maxsize,
            cancel_callback=cancel_callback,
        )

        for path in discovered:
            path_key = resolved_path_key(path)
            if path_key in seen_keys:
                continue
            seen_keys.add(path_key)
            collected_paths.append(path)
            if max_total_files > 0 and (already_collected_count + len(collected_paths)) >= max_total_files:
                truncated_by_file_limit = True
                break

        if truncated_by_file_limit:
            break

    return collected_paths, truncated_by_file_limit
