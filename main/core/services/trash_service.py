"""OS trash helpers for safe file removal operations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class TrashFailure:
    path: Path
    reason: str


@dataclass(frozen=True)
class TrashBatchResult:
    moved_paths: tuple[Path, ...]
    failures: tuple[TrashFailure, ...]
    # Set when the batch stopped early; moved_paths still lists what was already trashed.
    cancelled: bool = False


def move_paths_to_trash(
    paths: list[Path],
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> TrashBatchResult:
    """Move provided file paths to the OS trash, collecting failures.

    Cancelling stops the batch and returns what was moved so far, because trashed files
    cannot be put back and callers must still drop them from their own state.
    """
    moved: list[Path] = []
    failures: list[TrashFailure] = []
    cancelled = False
    send_to_trash, import_error = _resolve_send_to_trash()

    unique_paths = list(dict.fromkeys(paths))
    total_paths = len(unique_paths)
    for index, path in enumerate(unique_paths, start=1):
        if cancel_callback is not None and cancel_callback():
            cancelled = True
            break

        if send_to_trash is None:
            failures.append(
                TrashFailure(path=path, reason=import_error or "send2trash is not available")
            )
        elif not path.exists():
            failures.append(TrashFailure(path=path, reason="File not found"))
        else:
            try:
                send_to_trash(str(path))
                moved.append(path)
            except Exception as exc:
                failures.append(TrashFailure(path=path, reason=str(exc)))

        if progress_callback is not None:
            progress_callback(index, max(1, total_paths))

    return TrashBatchResult(
        moved_paths=tuple(moved),
        failures=tuple(failures),
        cancelled=cancelled,
    )


def _resolve_send_to_trash() -> tuple[Callable[[str], None] | None, str | None]:
    try:
        from send2trash import send2trash

        return send2trash, None
    except Exception as exc:
        return None, str(exc)
