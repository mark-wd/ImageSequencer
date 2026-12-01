"""Move-plan execution helpers used by Set Analysis consolidation."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..exceptions import OperationCancelledError
from ..models import ConsolidationPlanEntry
from ..path_utils import paths_match


@dataclass(frozen=True)
class MoveFailure:
    source_path: Path
    target_path: Path
    reason: str


@dataclass(frozen=True)
class MoveBatchResult:
    completed_entries: tuple[ConsolidationPlanEntry, ...]
    failures: tuple[MoveFailure, ...]
    rollback_failures: tuple[str, ...] = ()


def execute_move_plan(
    entries: list[ConsolidationPlanEntry],
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> MoveBatchResult:
    """Execute a move plan, moving every file back if any step fails or the plan is cancelled.

    Raises ``OperationCancelledError`` when a cancelled plan was fully undone. A cancelled
    plan that could not be fully undone is reported as a failure instead, so the files left
    behind are not lost from view.
    """
    completed_entries: list[ConsolidationPlanEntry] = []
    moved_entries: list[ConsolidationPlanEntry] = []
    total_entries = len(entries)

    def failed(entry: ConsolidationPlanEntry, reason: str, rollback_failures: list[str]) -> MoveBatchResult:
        return MoveBatchResult(
            completed_entries=(),
            failures=(MoveFailure(entry.source_path, entry.target_path, reason),),
            rollback_failures=tuple(rollback_failures),
        )

    for index, entry in enumerate(entries, start=1):
        if cancel_callback is not None and cancel_callback():
            rollback_failures = _rollback_moves(moved_entries)
            if rollback_failures:
                return failed(entry, "Cancelled", rollback_failures)
            raise OperationCancelledError()

        try:
            failure_reason = _move_entry(entry, moved_entries)
        except Exception as exc:
            failure_reason = str(exc)
        if failure_reason is not None:
            return failed(entry, failure_reason, _rollback_moves(moved_entries))

        completed_entries.append(entry)
        if progress_callback is not None:
            progress_callback(index, max(1, total_entries))

    return MoveBatchResult(completed_entries=tuple(completed_entries), failures=())


def _move_entry(entry: ConsolidationPlanEntry, moved_entries: list[ConsolidationPlanEntry]) -> str | None:
    """Move one entry, recording it in *moved_entries*; return a failure reason or ``None``."""
    if paths_match(entry.source_path, entry.target_path):
        return None
    if not entry.source_path.exists():
        return "File not found"

    entry.target_path.parent.mkdir(parents=True, exist_ok=True)
    if entry.target_path.exists():
        return "Target already exists"
    shutil.move(str(entry.source_path), str(entry.target_path))
    moved_entries.append(entry)
    return None


def _rollback_moves(entries: list[ConsolidationPlanEntry]) -> list[str]:
    errors: list[str] = []
    for entry in reversed(entries):
        try:
            if entry.target_path.exists() and not paths_match(entry.target_path, entry.source_path):
                entry.source_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(entry.target_path), str(entry.source_path))
        except Exception as exc:
            errors.append(f"{entry.target_path} -> {entry.source_path}: {exc!s}")
    return errors
