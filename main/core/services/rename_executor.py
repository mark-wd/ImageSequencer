"""Safe rename execution with rollback manifest support."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable
from uuid import uuid4

from ..exceptions import OperationCancelledError
from ..models import RenameOperationResult, RenamePlanEntry
from ..path_utils import absolute_path_text
from .rename_planner import validate_rename_plan


def execute_rename_plan(
    plan: list[RenamePlanEntry],
    rollback_dir: Path | None = None,
    write_rollback_manifest: bool = True,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> RenameOperationResult:
    """Execute rename plan using two-phase rename for collision safety."""
    if not plan:
        return RenameOperationResult(False, 0, "Rename plan is empty.")

    errors = validate_rename_plan(plan)
    if errors:
        return RenameOperationResult(False, 0, "Plan validation failed: " + " | ".join(errors))

    operations = []
    for entry in plan:
        # Compared with case preserved: a change of letter case alone is still a rename.
        if absolute_path_text(entry.source_path) == absolute_path_text(entry.target_path):
            continue

        operations.append(
            {
                "source": entry.source_path,
                "temp": _build_temp_path(entry.source_path),
                "target": entry.target_path,
                "state": "source",
            }
        )

    if not operations:
        return RenameOperationResult(True, 0, "Nothing to rename.")

    try:
        total_operations = len(operations)
        for index, op in enumerate(operations, start=1):
            if cancel_callback is not None and cancel_callback():
                raise OperationCancelledError()
            op["source"].rename(op["temp"])
            op["state"] = "temp"
            if progress_callback is not None:
                progress_callback("rename_phase_1", index, total_operations)

        for index, op in enumerate(operations, start=1):
            if cancel_callback is not None and cancel_callback():
                raise OperationCancelledError()
            # Every source is parked under a temporary name by now, so anything at a target is
            # a file created after validation, and POSIX rename would silently replace it.
            if op["target"].exists():
                raise FileExistsError(f"Target appeared during rename: {op['target']}")
            op["temp"].rename(op["target"])
            op["state"] = "final"
            if progress_callback is not None:
                progress_callback("rename_phase_2", index, total_operations)

    except Exception as exc:
        cancelled = isinstance(exc, OperationCancelledError)
        rollback_errors = _rollback_to_source(operations)
        message = "Rename cancelled." if cancelled else f"Rename failed: {exc!s}."
        if rollback_errors:
            message += " Rollback issues: " + " | ".join(rollback_errors)
        return RenameOperationResult(
            success=False,
            renamed_count=0,
            message=message,
            cancelled=cancelled,
            rollback_errors=tuple(rollback_errors),
        )

    message = f"Successfully renamed {len(operations)} file(s)."
    manifest_path: Path | None = None
    if write_rollback_manifest:
        # The files are already renamed, so a manifest problem must not report a failed rename.
        try:
            manifest_path = _write_rollback_manifest(operations, rollback_dir)
        except OSError as exc:
            message += f" The rollback manifest could not be written: {exc!s}"
    return RenameOperationResult(
        success=True,
        renamed_count=len(operations),
        message=message,
        rollback_manifest=manifest_path,
    )


def _build_temp_path(source: Path) -> Path:
    while True:
        candidate = source.with_name(f".__isq_tmp_{uuid4().hex}{source.suffix}")
        if not candidate.exists():
            return candidate


def _rollback_to_source(operations: list[dict]) -> list[str]:
    errors: list[str] = []
    for op in reversed(operations):
        state = op["state"]
        source: Path = op["source"]
        temp: Path = op["temp"]
        target: Path = op["target"]

        current: Path | None = None
        if state == "temp":
            current = temp
        elif state == "final":
            current = target

        if current is None:
            continue

        if current.exists():
            try:
                current.rename(source)
            except Exception as exc:
                errors.append(f"{current} -> {source}: {exc!s}")

    return errors


def _write_rollback_manifest(operations: list[dict], rollback_dir: Path | None) -> Path:
    base_dir = rollback_dir or operations[0]["target"].parent
    base_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = base_dir / f".image_sequencer_rollback_{timestamp}.json"

    payload = {
        "created_at": datetime.now().isoformat(),
        "renamed_count": len(operations),
        "entries": [
            {
                "original_path": str(op["source"]),
                "renamed_path": str(op["target"]),
            }
            for op in operations
        ],
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return manifest_path
