"""Bulk duplicate orchestration built on the shared duplicate-analysis kernel."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..models import BulkDedupeOptions
from .duplicate_finder import DuplicateGroup, DuplicateScanResult, find_duplicate_groups
from .image_discovery import collect_source_paths, normalize_source_folders


@dataclass(frozen=True)
class BulkDuplicateScanResult:
    source_folders: tuple[Path, ...]
    scanned_paths: tuple[Path, ...]
    duplicate_scan: DuplicateScanResult
    truncated_by_file_limit: bool = False

    @property
    def groups(self) -> list[DuplicateGroup]:
        return self.duplicate_scan.groups

    @property
    def duplicate_count(self) -> int:
        return sum(len(group.duplicate_paths) for group in self.groups)


def scan_bulk_duplicate_groups(
    source_folders: list[Path],
    supported_formats: set[str],
    options: BulkDedupeOptions,
    progress_callback: Callable[[dict[str, int | str]], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> BulkDuplicateScanResult:
    """Scan many folders, then run the shared duplicate kernel over the collected image set."""
    normalized_sources = normalize_source_folders(source_folders)

    collected_paths, truncated_by_file_limit = collect_source_paths(
        normalized_sources,
        supported_formats,
        recursive=bool(options.recursive),
        max_total_files=max(0, int(options.max_total_files)),
        seen_keys=set(),
        folder_callback=(
            None
            if progress_callback is None
            else lambda folder_index, total_sources, folder: progress_callback(
                {
                    "phase": "bulk_folder_scan",
                    "current": folder_index,
                    "total": total_sources,
                    "folder": str(folder),
                }
            )
        ),
        cancel_callback=cancel_callback,
    )

    duplicate_scan = find_duplicate_groups(
        collected_paths,
        confidence_threshold=options.confidence_threshold,
        include_near_duplicates=options.include_near_duplicates,
        max_pairwise_checks=options.max_pairwise_checks,
        ruleset=options.ruleset,
        progress_callback=(
            None
            if progress_callback is None
            else lambda phase, current, total: progress_callback(
                {
                    "phase": f"bulk_{phase}",
                    "current": current,
                    "total": total,
                }
            )
        ),
        cancel_callback=cancel_callback,
    )

    return BulkDuplicateScanResult(
        source_folders=tuple(normalized_sources),
        scanned_paths=tuple(collected_paths),
        duplicate_scan=duplicate_scan,
        truncated_by_file_limit=truncated_by_file_limit,
    )
